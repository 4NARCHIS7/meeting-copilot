// Meeting Copilot in the menu bar: a call starts and ends with one button, the app holds
// the Microphone and Screen & System Audio Recording permissions itself, and it starts the
// local server when none is running. The call is the same one `mc-agent` runs (AgentMac).
import AppKit
import SwiftUI

@main
struct MeetingCopilotApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @ObservedObject private var recorder = Recorder.shared

    var body: some Scene {
        MenuBarExtra {
            MenuView(recorder: recorder)
        } label: {
            MenuBarLabel(recorder: recorder)
        }
        .menuBarExtraStyle(.window)
    }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        // Only the menu bar, no Dock icon: also when run straight from .build, without the
        // bundle's LSUIElement.
        NSApp.setActivationPolicy(.accessory)
    }

    /// Quitting mid-call ends the call properly first, then stops the server this app
    /// started; a server started in a terminal is left alone.
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        let recorder = Recorder.shared
        guard recorder.needsTimeToQuit else { return .terminateNow }
        Task {
            await recorder.shutDown()
            NSApp.reply(toApplicationShouldTerminate: true)
        }
        return .terminateLater
    }
}
