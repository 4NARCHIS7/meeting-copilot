// The input macOS takes the microphone from, and the two permissions a call needs.
import AVFoundation
import CoreGraphics

public enum Microphone {
    /// The one chosen in Settings -> Sound -> Input, said for the user.
    public static func line() -> String {
        guard let device = AVCaptureDevice.default(for: .audio) else {
            return "Микрофон: устройство ввода не найдено"
        }
        return "Микрофон: \(device.localizedName)" + (isBluetoothDevice(device) ? " (Bluetooth)" : "")
    }

    /// AirPods and other Bluetooth headsets: their microphone is the usual suspect.
    public static var isBluetooth: Bool {
        AVCaptureDevice.default(for: .audio).map(isBluetoothDevice) ?? false
    }

    private static func isBluetoothDevice(_ device: AVCaptureDevice) -> Bool {
        let transport = UInt32(bitPattern: device.transportType)
        return transport == 0x626C_7565 || transport == 0x626C_6561  // 'blue', 'blea'
    }
}

/// Microphone, and Screen & System Audio Recording (macOS gives system audio only with it).
/// They belong to the app that runs the capture: the terminal for `mc-agent`, the menu bar
/// app for itself.
public enum Permissions {
    /// Asks for the microphone if macOS has not asked yet; true if it is allowed.
    public static func microphone() async -> Bool {
        await AVCaptureDevice.requestAccess(for: .audio)
    }

    /// True if allowed. If not, shows the system prompt (once: later it only opens
    /// nothing, and the user turns it on in System Settings), and the app must be restarted
    /// after the user allows it.
    public static func systemAudio() -> Bool {
        if CGPreflightScreenCaptureAccess() { return true }
        CGRequestScreenCaptureAccess()
        return false
    }
}
