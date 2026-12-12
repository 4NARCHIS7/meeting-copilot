// The call's audio and the microphone from one ScreenCaptureKit stream.
import AgentCore
import CoreMedia
import ScreenCaptureKit

/// Hands out each channel's audio as 100 ms frames on one clock. All buffers arrive on one
/// serial queue, so the converters and timelines need no locks.
final class Capture: NSObject, SCStreamOutput, SCStreamDelegate {
    private let queue = DispatchQueue(label: "mc-agent.audio")
    private var stream: SCStream?
    private var converters: [Channel: Converter] = [:]
    private var timelines: [Channel: Timeline] = [:]
    private var meters: [Channel: LevelMeter] = [:]
    private var healths: [Channel: ChannelHealth] = [:]
    private var zero: CMTime?  // the first buffer's time: the call's time zero
    private let onFrame: (Channel, ArraySlice<Int16>) -> Void
    private let onStop: (Error) -> Void

    init(
        onFrame: @escaping (Channel, ArraySlice<Int16>) -> Void,
        onStop: @escaping (Error) -> Void
    ) {
        self.onFrame = onFrame
        self.onStop = onStop
    }

    func start(system: Bool, microphone: Bool) async throws {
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
        for channel in [Channel.me, .them] {
            converters[channel] = Converter()
            timelines[channel] = Timeline()
            meters[channel] = LevelMeter()
            healths[channel] = ChannelHealth()
        }
        if system { try stream.addStreamOutput(self, type: .audio, sampleHandlerQueue: queue) }
        if microphone {
            try stream.addStreamOutput(self, type: .microphone, sampleHandlerQueue: queue)
        }
        // Frames nobody takes are logged as dropped; this output takes and ignores them.
        try stream.addStreamOutput(self, type: .screen, sampleHandlerQueue: queue)
        try await stream.startCapture()
        self.stream = stream
    }

    /// Stops capturing and hands out what is left of each channel.
    func stop() async {
        try? await stream?.stopCapture()
        stream = nil
        queue.sync {
            for channel in [Channel.me, .them] {
                if let rest = timelines[channel]?.flush() { onFrame(channel, rest) }
            }
        }
    }

    /// What each channel delivered since the start (see ``ChannelHealth``).
    func health() -> [Channel: ChannelHealth] {
        queue.sync { healths }
    }

    /// dBFS per channel since the last call, for the level meter.
    func levels() -> [Channel: Double?] {
        queue.sync {
            var out: [Channel: Double?] = [:]
            for channel in [Channel.me, .them] { out[channel] = meters[channel]?.take() }
            return out
        }
    }

    // MARK: SCStreamOutput, SCStreamDelegate

    func stream(
        _ stream: SCStream, didOutputSampleBuffer sample: CMSampleBuffer,
        of type: SCStreamOutputType
    ) {
        let channel: Channel
        switch type {
        case .audio: channel = .them
        case .microphone: channel = .me
        default: return
        }
        guard let converter = converters[channel] else { return }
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

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        onStop(error)
    }
}

enum AgentError: Error, CustomStringConvertible {
    case noDisplay

    var description: String {
        switch self {
        case .noDisplay: "ScreenCaptureKit sees no display to capture the audio from"
        }
    }
}
