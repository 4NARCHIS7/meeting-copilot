// The call's audio and the microphone from one ScreenCaptureKit stream.
//
// A stream keeps the input device it was started with badly: when macOS switches the
// default input mid-call (AirPods connecting, headphones unplugged), the microphone of a
// running stream delivered only scraps of speech. So a switch starts a fresh stream on the
// new device; the old one is stopped in the background and whatever it still hands out is
// ignored. Both streams' buffers carry host-clock times, so the call's clock goes on
// unchanged and the short gap is filled with silence by the timeline.
import AgentCore
import CoreMedia
import ScreenCaptureKit

/// Hands out each channel's audio as 100 ms frames on one clock. All buffers arrive on one
/// serial queue, so the converters and timelines need no locks.
public final class Capture: NSObject, SCStreamOutput, SCStreamDelegate, @unchecked Sendable {
    private let queue = DispatchQueue(label: "mc-agent.audio")
    private let lock = NSLock()
    private var current: SCStream?  // the stream whose buffers count; under the lock
    private var stopped = false  // under the lock: a restart racing the end starts nothing
    private var system = true
    private var microphone = true
    private var converters: [Channel: Converter] = [:]
    private var timelines: [Channel: Timeline] = [:]
    private var meters: [Channel: LevelMeter] = [:]
    private var healths: [Channel: ChannelHealth] = [:]
    private var zero: CMTime?  // the first buffer's time: the call's time zero
    private let onFrame: (Channel, ArraySlice<Int16>) -> Void
    private let onStop: (Error) -> Void

    public init(
        onFrame: @escaping (Channel, ArraySlice<Int16>) -> Void,
        onStop: @escaping (Error) -> Void
    ) {
        self.onFrame = onFrame
        self.onStop = onStop
    }

    public func start(system: Bool, microphone: Bool) async throws {
        self.system = system
        self.microphone = microphone
        for channel in [Channel.me, .them] {
            converters[channel] = Converter()
            timelines[channel] = Timeline()
            meters[channel] = LevelMeter()
            healths[channel] = ChannelHealth()
        }
        try await open()
    }

    /// A fresh stream on the current default input; the old one, if any, is let go. If the
    /// fresh one does not start, the old one goes on counting.
    public func restart() async throws {
        let old = lock.withLock { current }
        do {
            try await open()
        } catch {
            lock.withLock { if !stopped { current = old } }
            throw error
        }
        if let old { Task { await Capture.stop(old, within: 3) } }
    }

    private func open() async throws {
        let content = try await SCShareableContent.excludingDesktopWindows(
            false, onScreenWindowsOnly: true)
        guard let display = content.displays.first else { throw AgentError.noDisplay }
        // Audio of the whole system, not of one app: works with any call app or browser.
        let filter = SCContentFilter(display: display, excludingApplications: [], exceptingWindows: [])
        let config = SCStreamConfiguration()
        config.capturesAudio = system
        config.excludesCurrentProcessAudio = true
        config.sampleRate = 48_000
        config.channelCount = 2
        config.captureMicrophone = microphone  // the default input device
        // The stream always captures video too: as little of it as possible.
        config.width = 2
        config.height = 2
        config.minimumFrameInterval = CMTime(value: 1, timescale: 1)
        config.queueDepth = 3

        let stream = SCStream(filter: filter, configuration: config, delegate: self)
        if system { try stream.addStreamOutput(self, type: .audio, sampleHandlerQueue: queue) }
        if microphone {
            try stream.addStreamOutput(self, type: .microphone, sampleHandlerQueue: queue)
        }
        // Frames nobody takes are logged as dropped; this output takes and ignores them.
        try stream.addStreamOutput(self, type: .screen, sampleHandlerQueue: queue)
        let open = lock.withLock { () -> Bool in
            if stopped { return false }
            current = stream  // from now on only its buffers count
            return true
        }
        guard open else { return }
        try await stream.startCapture()
    }

    /// Stops capturing and hands out what is left of each channel. Waits for the stream to
    /// answer 3 s at most, so the end of a call never hangs on it.
    public func stop() async {
        let stream = lock.withLock { () -> SCStream? in
            defer {
                current = nil
                stopped = true
            }
            return current
        }
        if let stream { await Capture.stop(stream, within: 3) }
        queue.sync {
            for channel in [Channel.me, .them] {
                if let rest = timelines[channel]?.flush() { onFrame(channel, rest) }
            }
        }
    }

    private static func stop(_ stream: SCStream, within seconds: Double) async {
        await firstOf(
            { try? await stream.stopCapture() },
            { try? await Task.sleep(for: .seconds(seconds)) })
    }

    /// What each channel delivered since the start (see ``ChannelHealth``).
    public func health() -> [Channel: ChannelHealth] {
        queue.sync { healths }
    }

    /// dBFS per channel since the last call, for the level meter.
    public func levels() -> [Channel: Double?] {
        queue.sync {
            var out: [Channel: Double?] = [:]
            for channel in [Channel.me, .them] { out[channel] = meters[channel]?.take() }
            return out
        }
    }

    // MARK: SCStreamOutput, SCStreamDelegate

    public func stream(
        _ stream: SCStream, didOutputSampleBuffer sample: CMSampleBuffer,
        of type: SCStreamOutputType
    ) {
        let channel: Channel
        switch type {
        case .audio: channel = .them
        case .microphone: channel = .me
        default: return
        }
        guard lock.withLock({ stream === current }), let converter = converters[channel] else {
            return  // a stream being let go after a device switch
        }
        let samples = sample.isValid ? converter.convert(sample) : []
        healths[channel]?.record(
            format: converter.lastFormat, samples: samples,
            failure: sample.isValid ? converter.lastFailure : "буфер повреждён")
        guard !samples.isEmpty else { return }
        let time = sample.presentationTimeStamp
        if zero == nil { zero = time }
        let seconds = max(0, (time - zero!).seconds)
        let position = seconds.isFinite ? Int(seconds * Double(Wire.sampleRate)) : 0
        meters[channel]?.add(samples)
        for frame in timelines[channel]?.add(samples, at: position) ?? [] {
            onFrame(channel, frame)
        }
    }

    public func stream(_ stream: SCStream, didStopWithError error: Error) {
        if lock.withLock({ stream === current }) { onStop(error) }
    }
}

public enum AgentError: Error, CustomStringConvertible {
    case noDisplay

    public var description: String {
        switch self {
        case .noDisplay: "ScreenCaptureKit sees no display to capture the audio from"
        }
    }
}
