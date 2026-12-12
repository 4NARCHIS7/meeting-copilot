// The microphone straight from Core Audio (AVAudioEngine), past ScreenCaptureKit: the second
// half of `mc-agent --test-audio`, so a microphone that ScreenCaptureKit does not deliver
// can be told apart from one that is silent everywhere.
import AVFoundation
import AgentCore

final class MicTap {
    private let engine = AVAudioEngine()
    private let converter = Converter()
    private let lock = NSLock()
    private var health = ChannelHealth()
    private var meter = LevelMeter()

    enum Failure: Error, CustomStringConvertible {
        case noInput

        var description: String { "у Mac нет устройства ввода (формат без частоты или каналов)" }
    }

    func start() throws {
        let input = engine.inputNode
        let format = input.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else { throw Failure.noInput }
        input.installTap(onBus: 0, bufferSize: 4_096, format: format) { [weak self] buffer, _ in
            self?.take(buffer)
        }
        engine.prepare()
        try engine.start()
    }

    func stop() {
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
    }

    func level() -> Double? { lock.withLock { meter.take() } }
    func snapshot() -> ChannelHealth { lock.withLock { health } }

    private func take(_ buffer: AVAudioPCMBuffer) {
        let samples = converter.convert(buffer)
        lock.withLock {
            health.record(format: converter.lastFormat, samples: samples, failure: converter.lastFailure)
            meter.add(samples)
        }
    }
}
