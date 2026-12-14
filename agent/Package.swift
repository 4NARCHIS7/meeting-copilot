// swift-tools-version: 6.0
// The Mac capture agent: records a call (system audio + microphone, ScreenCaptureKit) and
// streams it to the local Meeting Copilot server. Two front ends run the same call: the
// `mc-agent` command and the menu bar app (`mc-menubar`, bundled by app/make-app.sh).
// Builds with the Command Line Tools alone.
import PackageDescription

let package = Package(
    name: "mc-agent",
    platforms: [.macOS(.v15)],  // ScreenCaptureKit captures the microphone from macOS 15 on
    products: [
        .executable(name: "mc-agent", targets: ["mc-agent"]),
        .executable(name: "mc-menubar", targets: ["MenuBar"]),
    ],
    targets: [
        // Everything that needs no microphone, screen or network: tested with `swift test`.
        .target(name: "AgentCore"),
        // The call on this Mac: ScreenCaptureKit, Core Audio, the WebSocket.
        .target(name: "AgentMac", dependencies: ["AgentCore"]),
        .executableTarget(name: "mc-agent", dependencies: ["AgentCore", "AgentMac"]),
        .executableTarget(name: "MenuBar", dependencies: ["AgentCore", "AgentMac"]),
        .testTarget(name: "AgentCoreTests", dependencies: ["AgentCore"]),
    ],
    swiftLanguageModes: [.v5]
)
