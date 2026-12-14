// Tells when macOS switches the default input mid-call: headphones put on or taken off,
// AirPods connecting to this Mac after the call started, a choice in Settings -> Sound.
import CoreAudio
import Foundation

public final class InputWatch {
    private var address = AudioObjectPropertyAddress(
        mSelector: kAudioHardwarePropertyDefaultInputDevice,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain)
    private let queue = DispatchQueue(label: "mc-agent.input-watch")
    private let block: AudioObjectPropertyListenerBlock

    public init(onChange: @escaping @Sendable () -> Void) {
        block = { _, _ in onChange() }
        AudioObjectAddPropertyListenerBlock(
            AudioObjectID(kAudioObjectSystemObject), &address, queue, block)
    }

    public func stop() {
        AudioObjectRemovePropertyListenerBlock(
            AudioObjectID(kAudioObjectSystemObject), &address, queue, block)
    }
}

