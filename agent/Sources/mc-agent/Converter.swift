// Any audio buffer ScreenCaptureKit hands out -> 16 kHz mono 16-bit PCM.
import AVFAudio
import AgentCore
import CoreMedia

/// One per channel: the resampler keeps state between buffers, so a channel's audio flows
/// through it without clicks at buffer borders. Rebuilt when the input format changes
/// (another microphone was picked, for example).
final class Converter {
    private let output = AVAudioFormat(
        commonFormat: .pcmFormatInt16, sampleRate: Double(Wire.sampleRate), channels: 1,
        interleaved: true)!
    private var converter: AVAudioConverter?
    private var input: AVAudioFormat?

    func convert(_ sample: CMSampleBuffer) -> [Int16] {
        let frames = AVAudioFrameCount(CMSampleBufferGetNumSamples(sample))
        guard frames > 0, let description = CMSampleBufferGetFormatDescription(sample) else {
            return []
        }
        let format = AVAudioFormat(cmAudioFormatDescription: description)
        if format != input {
            input = format
            converter = AVAudioConverter(from: format, to: output)
            converter?.downmix = true  // stereo -> mono mixes both sides instead of taking one
        }
        guard let converter,
            let source = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames)
        else { return [] }
        source.frameLength = frames
        let copied = CMSampleBufferCopyPCMDataIntoAudioBufferList(
            sample, at: 0, frameCount: Int32(frames), into: source.mutableAudioBufferList)
        guard copied == noErr else { return [] }

        let capacity = AVAudioFrameCount(Double(frames) * output.sampleRate / format.sampleRate) + 64
        guard let target = AVAudioPCMBuffer(pcmFormat: output, frameCapacity: capacity) else {
            return []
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
        guard status != .error, let data = target.int16ChannelData else { return [] }
        return Array(UnsafeBufferPointer(start: data[0], count: Int(target.frameLength)))
    }
}
