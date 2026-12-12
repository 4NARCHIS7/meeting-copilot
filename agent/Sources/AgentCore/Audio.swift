// Any audio buffer the Mac hands out -> 16 kHz mono 16-bit PCM, and a record of what each
// channel really delivered: a microphone that sends nothing, sends what cannot be read or
// sends pure zeros must be noticed during the call, not after it.
import AVFAudio
import CoreMedia

/// One per channel: the resampler keeps state between buffers, so a channel's audio flows
/// through it without clicks at buffer borders. Rebuilt when the input format changes
/// (another microphone was picked, Bluetooth headphones switched profile).
public final class Converter {
    private let output = AVAudioFormat(
        commonFormat: .pcmFormatInt16, sampleRate: Double(Wire.sampleRate), channels: 1,
        interleaved: true)!
    private var converter: AVAudioConverter?
    private var input: AVAudioFormat?

    /// Why the last buffer gave no samples (nil: it gave some).
    public private(set) var lastFailure: String?
    /// The format of the last buffer, as ``describe(_:)`` puts it.
    public private(set) var lastFormat: String?

    public init() {}

    /// A ScreenCaptureKit buffer.
    public func convert(_ sample: CMSampleBuffer) -> [Int16] {
        let frames = AVAudioFrameCount(CMSampleBufferGetNumSamples(sample))
        guard let description = CMSampleBufferGetFormatDescription(sample),
            CMFormatDescriptionGetMediaType(description) == kCMMediaType_Audio
        else { return failed("в буфере нет описания аудиоформата", format: nil) }
        let format = AVAudioFormat(cmAudioFormatDescription: description)
        guard frames > 0 else { return failed("пустой буфер", format: format) }
        guard let source = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames) else {
            return failed("формат не PCM", format: format)
        }
        source.frameLength = frames
        let status = CMSampleBufferCopyPCMDataIntoAudioBufferList(
            sample, at: 0, frameCount: Int32(frames), into: source.mutableAudioBufferList)
        guard status == noErr else {
            return failed("звук не копируется из буфера (OSStatus \(status))", format: format)
        }
        return convert(source)
    }

    /// An AVAudioEngine buffer, or one already copied out of a sample buffer.
    public func convert(_ source: AVAudioPCMBuffer) -> [Int16] {
        let format = source.format
        guard source.frameLength > 0 else { return failed("пустой буфер", format: format) }
        guard format.sampleRate > 0, format.channelCount > 0 else {
            return failed("формат без частоты или каналов", format: format)
        }
        if format != input {
            input = format
            converter = AVAudioConverter(from: format, to: output)
            converter?.downmix = true  // stereo -> mono mixes both sides instead of taking one
        }
        guard let converter else {
            return failed("нет преобразования в 16 кГц моно", format: format)
        }
        let capacity =
            AVAudioFrameCount(Double(source.frameLength) * output.sampleRate / format.sampleRate) + 64
        guard let target = AVAudioPCMBuffer(pcmFormat: output, frameCapacity: capacity) else {
            return failed("не выделился буфер", format: format)
        }
        var given = false
        var error: NSError?
        let status = converter.convert(to: target, error: &error) { _, state in
            if given {
                state.pointee = .noDataNow  // more will come: keep the resampler's state
                return nil
            }
            given = true
            state.pointee = .haveData
            return source
        }
        guard status != .error, let data = target.int16ChannelData else {
            let why = error.map { " (\($0.domain) \($0.code))" } ?? ""
            return failed("преобразование не удалось\(why)", format: format)
        }
        lastFailure = nil
        lastFormat = Converter.describe(format)
        return Array(UnsafeBufferPointer(start: data[0], count: Int(target.frameLength)))
    }

    private func failed(_ why: String, format: AVAudioFormat?) -> [Int16] {
        lastFailure = why
        lastFormat = format.map(Converter.describe) ?? "неизвестен"
        return []
    }

    /// "24000 Гц, 1 кан., Float32" - for the terminal and for bug reports.
    public static func describe(_ format: AVAudioFormat) -> String {
        let kind: String
        switch format.commonFormat {
        case .pcmFormatFloat32: kind = "Float32"
        case .pcmFormatFloat64: kind = "Float64"
        case .pcmFormatInt16: kind = "Int16"
        case .pcmFormatInt32: kind = "Int32"
        default: kind = "другой формат"
        }
        let layout = format.channelCount > 1 ? (format.isInterleaved ? ", вперемешку" : ", раздельно") : ""
        return "\(Int(format.sampleRate)) Гц, \(format.channelCount) кан., \(kind)\(layout)"
    }
}

/// What one channel delivered since the start: counters only, so two snapshots taken some
/// seconds apart tell what it did in between.
public struct ChannelHealth: Sendable, Equatable {
    public private(set) var buffers = 0  // buffers the Mac handed over
    public private(set) var unreadable = 0  // of them, ones that gave no samples
    public private(set) var samples = 0  // 16 kHz samples that came out
    public private(set) var audible = 0  // of them, ones that are not exactly zero
    public private(set) var peak: Int16 = 0
    public private(set) var formats: [String] = []  // every format seen, in order
    public private(set) var failure: String?  // the last reason a buffer gave nothing

    public init() {}

    public mutating func record(format: String?, samples converted: [Int16], failure why: String?) {
        buffers += 1
        if let format, !formats.contains(format) { formats.append(format) }
        guard !converted.isEmpty else {
            unreadable += 1
            failure = why ?? failure
            return
        }
        samples += converted.count
        for s in converted where s != 0 {
            audible += 1
            peak = max(peak, s == .min ? .max : abs(s))
        }
    }

    public enum Verdict: Equatable, Sendable {
        case nothing  // no buffer at all
        case unreadable(String)  // buffers, but none could be read
        case silence  // samples, all exactly zero: a real microphone always hears some noise
        case sound
    }

    /// What the channel did since ``earlier`` (by default: since the start).
    public func verdict(since earlier: ChannelHealth = ChannelHealth()) -> Verdict {
        if buffers == earlier.buffers { return .nothing }
        if samples == earlier.samples { return .unreadable(failure ?? "причина неизвестна") }
        if audible == earlier.audible { return .silence }
        return .sound
    }

    /// One line for the terminal.
    public var report: String {
        let format = formats.isEmpty ? "" : ", формат: " + formats.joined(separator: " → ")
        let level = Int((20 * log10(max(Double(peak) / 32768, 1e-5))).rounded())  // never "-0"
        switch verdict() {
        case .nothing: return "буферов нет"
        case .unreadable(let why): return "\(buffers) буф., ни один не прочитан: \(why)\(format)"
        case .silence: return "\(buffers) буф., только нули (полная тишина)\(format)"
        case .sound:
            let lost = unreadable > 0 ? ", не прочитано \(unreadable)" : ""
            return "\(buffers) буф.\(lost), звук есть (пик \(level) dBFS)\(format)"
        }
    }
}
