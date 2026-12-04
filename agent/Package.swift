// swift-tools-version: 6.0
// The Mac capture agent: records a call (system audio + microphone, ScreenCaptureKit) and
// streams it to the local Meeting Copilot server. Builds with the Command Line Tools alone.
import PackageDescription

let package = Package(
    name: "mc-agent",
    platforms: [.macOS(.v15)],  // ScreenCaptureKit captures the microphone from macOS 15 on
    products: [.executable(name: "mc-agent", targets: ["mc-agent"])],
    targets: [
        // Everything that needs no microphone, screen or network: tested with `swift test`.
        .target(name: "AgentCore"),
        .executableTarget(name: "mc-agent", dependencies: ["AgentCore"]),
        .testTarget(name: "AgentCoreTests", dependencies: ["AgentCore"]),
    ],
    swiftLanguageModes: [.v5]
)
