// One channel's audio on the call's clock.
//
// The microphone and the system audio arrive as separate buffers that start at slightly
// different moments and may skip (a device switch, a busy machine). The server places
// every sample by its count from the start of the channel and compares the two channels'
// times to recognise the loudspeakers' echo in the microphone, so both must stay on one
// clock: the first buffer of the call is time zero, and a channel that starts later or
// skips gets silence until its buffers line up again.
import Foundation

public struct Timeline: Sendable {
    /// A jump in the timestamps smaller than this is jitter, not a gap.
    public static let tolerance = Wire.sampleRate / 20  // 50 ms
    /// A larger jump is a broken timestamp: it is not filled with hours of silence.
    public static let maxGap = Wire.sampleRate * 10

    public private(set) var sent = 0  // samples handed out in whole frames so far
    private var pending: [Int16] = []

    public init() {}

    /// Samples whose first one belongs at ``position`` (samples from the call's start).
    /// Returns the whole 100 ms frames now ready to send.
    public mutating func add(_ samples: [Int16], at position: Int) -> [ArraySlice<Int16>] {
        let gap = position - (sent + pending.count)
        if gap > Timeline.tolerance && gap <= Timeline.maxGap {
            pending.append(contentsOf: repeatElement(0, count: gap))
        }
        // Behind the clock (jitter, overlap): nothing is dropped, the samples just follow.
        pending.append(contentsOf: samples)
        return takeFrames()
    }

    /// The end of the call: what is left, less than a frame.
    public mutating func flush() -> ArraySlice<Int16>? {
        defer { pending.removeAll() }
        guard !pending.isEmpty else { return nil }
        sent += pending.count
        return pending[...]
    }

    private mutating func takeFrames() -> [ArraySlice<Int16>] {
        let count = pending.count / Wire.frameSamples
        guard count > 0 else { return [] }
        let size = count * Wire.frameSamples
        let ready = Array(pending[..<size])
        pending.removeFirst(size)
        sent += size
        return stride(from: 0, to: size, by: Wire.frameSamples).map {
            ready[$0..<($0 + Wire.frameSamples)]
        }
    }
}

/// The loudness of a channel since the last look, for the terminal's level meter.
public struct LevelMeter: Sendable {
    private var sumSquares = 0.0
    private var count = 0

    public init() {}

    public mutating func add(_ samples: [Int16]) {
        for s in samples {
            let x = Double(s) / 32768
            sumSquares += x * x
        }
        count += samples.count
    }

    /// dBFS of the samples since the last call (nil: none arrived), then starts over.
    public mutating func take() -> Double? {
        defer { sumSquares = 0; count = 0 }
        guard count > 0 else { return nil }
        let rms = (sumSquares / Double(count)).squareRoot()
        return 20 * log10(max(rms, 1e-5))
    }

    /// How full a level meter is, 0...1, for -60...0 dBFS; nil (no sound) is empty.
    public static func fraction(_ db: Double?) -> Double {
        guard let db else { return 0 }
        return ((db + 60) / 60).clamped(to: 0...1)
    }

    /// A ten-step bar for -60...0 dBFS.
    public static func bar(_ db: Double?) -> String {
        guard let db else { return "  нет звука " }
        let steps = Int(((db + 60) / 6).rounded()).clamped(to: 0...10)
        return "[" + String(repeating: "#", count: steps) + String(repeating: ".", count: 10 - steps) + "]"
    }
}

extension Comparable {
    func clamped(to range: ClosedRange<Self>) -> Self {
        min(max(self, range.lowerBound), range.upperBound)
    }
}
