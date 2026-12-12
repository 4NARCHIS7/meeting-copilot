import AVFAudio
import CoreMedia
import Foundation
import Testing

@testable import AgentCore

/// A 440 Hz tone at half scale, ``seconds`` long, in buffers of 1024 frames.
func tone(_ format: AVAudioFormat, seconds: Double = 0.5) -> [AVAudioPCMBuffer] {
    let total = Int(format.sampleRate * seconds)
    let channels = Int(format.channelCount)
    var buffers: [AVAudioPCMBuffer] = []
    var start = 0
    while start < total {
        let count = min(1_024, total - start)
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count))!
        buffer.frameLength = AVAudioFrameCount(count)
        for i in 0..<count {
            let x = 0.5 * sin(2 * Double.pi * 440 * Double(start + i) / format.sampleRate)
            for c in 0..<channels {
                switch (format.commonFormat, format.isInterleaved) {
                case (.pcmFormatFloat32, false): buffer.floatChannelData![c][i] = Float(x)
                case (.pcmFormatFloat32, true): buffer.floatChannelData![0][i * channels + c] = Float(x)
                case (.pcmFormatInt16, false): buffer.int16ChannelData![c][i] = Int16(x * 32_767)
                case (.pcmFormatInt16, true): buffer.int16ChannelData![0][i * channels + c] = Int16(x * 32_767)
                default: fatalError("not a test format")
                }
            }
        }
        buffers.append(buffer)
        start += count
    }
    return buffers
}

/// The buffer as ScreenCaptureKit hands it out: a CMSampleBuffer with an audio format.
func sampleBuffer(_ pcm: AVAudioPCMBuffer, at frame: Int) throws -> CMSampleBuffer {
    var description: CMAudioFormatDescription?
    try #require(
        CMAudioFormatDescriptionCreate(
            allocator: nil, asbd: pcm.format.streamDescription, layoutSize: 0, layout: nil,
            magicCookieSize: 0, magicCookie: nil, extensions: nil,
            formatDescriptionOut: &description) == noErr)
    let rate = CMTimeScale(pcm.format.sampleRate)
    var timing = CMSampleTimingInfo(
        duration: CMTime(value: 1, timescale: rate),
        presentationTimeStamp: CMTime(value: CMTimeValue(frame), timescale: rate),
        decodeTimeStamp: .invalid)
    var sample: CMSampleBuffer?
    try #require(
        CMSampleBufferCreate(
            allocator: nil, dataBuffer: nil, dataReady: false, makeDataReadyCallback: nil,
            refcon: nil, formatDescription: description, sampleCount: CMItemCount(pcm.frameLength),
            sampleTimingEntryCount: 1, sampleTimingArray: &timing, sampleSizeEntryCount: 0,
            sampleSizeArray: nil, sampleBufferOut: &sample) == noErr)
    let buffer = try #require(sample)
    try #require(
        CMSampleBufferSetDataBufferFromAudioBufferList(
            buffer, blockBufferAllocator: nil, blockBufferMemoryAllocator: nil, flags: 0,
            bufferList: pcm.audioBufferList) == noErr)
    return buffer
}

struct TestFormat: CustomStringConvertible, Sendable {
    let name: String
    let rate: Double
    let channels: AVAudioChannelCount
    let common: AVAudioCommonFormat
    let interleaved: Bool

    var format: AVAudioFormat {
        AVAudioFormat(commonFormat: common, sampleRate: rate, channels: channels, interleaved: interleaved)!
    }
    var description: String { name }
}

@Suite struct ConverterTests {
    static let formats = [
        TestFormat(name: "system audio", rate: 48_000, channels: 2, common: .pcmFormatFloat32, interleaved: false),
        TestFormat(name: "built-in mic", rate: 48_000, channels: 1, common: .pcmFormatFloat32, interleaved: false),
        TestFormat(name: "AirPods, hands-free", rate: 24_000, channels: 1, common: .pcmFormatFloat32, interleaved: false),
        TestFormat(name: "older headset", rate: 16_000, channels: 1, common: .pcmFormatFloat32, interleaved: false),
        TestFormat(name: "16-bit mono", rate: 16_000, channels: 1, common: .pcmFormatInt16, interleaved: true),
        TestFormat(name: "USB, 16-bit stereo", rate: 44_100, channels: 2, common: .pcmFormatInt16, interleaved: true),
    ]

    @Test(arguments: formats)
    func everyMicrophoneFormatBecomes16kHzMono(_ test: TestFormat) throws {
        let converter = Converter()
        var health = ChannelHealth()
        var out: [Int16] = []
        var frame = 0
        for pcm in tone(test.format) {
            let samples = converter.convert(try sampleBuffer(pcm, at: frame))
            health.record(format: converter.lastFormat, samples: samples, failure: converter.lastFailure)
            out += samples
            frame += Int(pcm.frameLength)
        }
        // Half a second at 16 kHz, give or take the resampler's own delay.
        #expect(abs(out.count - 8_000) <= 160, "\(out.count) samples")
        let rms = (out.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(max(out.count, 1))).squareRoot()
        #expect(rms > 0.25 * 32_768, "rms \(rms)")  // the tone came through, at about -9 dBFS
        #expect(health.verdict() == .sound && health.unreadable == 0)
        #expect(health.formats == [Converter.describe(test.format)])
        #expect(converter.lastFailure == nil)
    }

    @Test func aFormatChangeMidCallIsFollowed() throws {
        // Bluetooth headphones switch to the hands-free profile when the microphone opens.
        let converter = Converter()
        var health = ChannelHealth()
        for test in [Self.formats[1], Self.formats[2]] {
            for pcm in tone(test.format, seconds: 0.2) {
                let samples = converter.convert(try sampleBuffer(pcm, at: 0))
                health.record(format: converter.lastFormat, samples: samples, failure: converter.lastFailure)
            }
        }
        #expect(health.formats == ["48000 Гц, 1 кан., Float32", "24000 Гц, 1 кан., Float32"])
        #expect(health.verdict() == .sound && health.unreadable == 0)
    }

    @Test func anEmptyBufferIsAFailureWithAReason() {
        let converter = Converter()
        let empty = AVAudioPCMBuffer(pcmFormat: Self.formats[2].format, frameCapacity: 16)!
        #expect(converter.convert(empty).isEmpty)
        #expect(converter.lastFailure == "пустой буфер")
        #expect(converter.lastFormat == "24000 Гц, 1 кан., Float32")
    }

    @Test func formatsAreDescribedForBugReports() {
        #expect(Converter.describe(Self.formats[0].format) == "48000 Гц, 2 кан., Float32, раздельно")
        #expect(Converter.describe(Self.formats[5].format) == "44100 Гц, 2 кан., Int16, вперемешку")
    }
}

@Suite struct ChannelHealthTests {
    @Test func whatAChannelDidIsTold() {
        var health = ChannelHealth()
        #expect(health.verdict() == .nothing && health.report == "буферов нет")

        health.record(format: "24000 Гц, 1 кан., Float32", samples: [], failure: "звук не копируется")
        #expect(health.verdict() == .unreadable("звук не копируется"))
        #expect(health.report.contains("ни один не прочитан: звук не копируется"))

        health.record(format: "24000 Гц, 1 кан., Float32", samples: [0, 0, 0], failure: nil)
        #expect(health.verdict() == .silence && health.report.contains("только нули"))

        health.record(format: "24000 Гц, 1 кан., Float32", samples: [0, 16_384, -32_768], failure: nil)
        #expect(health.verdict() == .sound && health.peak == .max && health.audible == 2)
        #expect(health.report == "3 буф., не прочитано 1, звук есть (пик 0 dBFS), формат: 24000 Гц, 1 кан., Float32")
    }

    @Test func aWindowIsJudgedOnItsOwn() {
        var health = ChannelHealth()
        health.record(format: "f", samples: [5, 6], failure: nil)
        let before = health
        // Then the microphone went quiet for good: zeros only.
        health.record(format: "f", samples: [0, 0], failure: nil)
        #expect(health.verdict() == .sound)  // since the start: there was sound
        #expect(health.verdict(since: before) == .silence)  // in the window: none
        let later = health
        #expect(health.verdict(since: later) == .nothing)  // no buffer since
        health.record(format: "f", samples: [], failure: "конвертер")
        #expect(health.verdict(since: later) == .unreadable("конвертер"))
    }
}

@Suite struct TestAudioOptionTests {
    @Test func theSoundCheckNeedsNoServer() throws {
        let o = try Options.parse(["--test-audio"])
        #expect(o.testAudio && !o.check && o.channels == [.me, .them])
        #expect(try Options.parse(["--test-audio", "--no-system"]).channels == [.me])
        #expect(Options.usage.contains("--test-audio"))
    }
}
