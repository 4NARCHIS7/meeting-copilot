// The menu: the call's title and channels, the button, the levels, what went wrong.
import AgentCore
import AppKit
import SwiftUI

struct MenuBarLabel: View {
    @ObservedObject var recorder: Recorder

    var body: some View {
        let model = recorder.model
        if let time = model.menuBarText(at: recorder.now) {
            HStack(spacing: 4) {
                Image(systemName: model.symbol)
                Text(time).monospacedDigit()
            }
        } else {
            Image(systemName: model.symbol)
        }
    }
}

struct MenuView: View {
    @ObservedObject var recorder: Recorder
    @AppStorage("microphone") private var microphone = true
    @AppStorage("systemAudio") private var systemAudio = true
    @AppStorage("summary") private var summary = true

    private var model: MenuModel { recorder.model }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                Text("Meeting Copilot").font(.headline)
                Text(model.status(at: recorder.now))
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .monospacedDigit()
            }

            VStack(alignment: .leading, spacing: 6) {
                TextField(
                    "Название встречи", text: $recorder.title,
                    prompt: Text("Название встречи (необязательно)")
                )
                .textFieldStyle(.roundedBorder)
                Toggle("Микрофон («я»)", isOn: $microphone)
                Toggle("Звук звонка («собеседник»)", isOn: $systemAudio)
                Toggle("Сводка по ходу звонка", isOn: $summary)
                if !microphone && !systemAudio {
                    Text("Включите хотя бы один канал.").font(.caption).foregroundStyle(.secondary)
                }
            }
            .disabled(model.isBusy)

            Button {
                recorder.press(
                    Recorder.Choice(
                        title: recorder.title, microphone: microphone, system: systemAudio, summary: summary))
            } label: {
                Text(model.button).frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .tint(model.isRecording ? .red : .accentColor)
            .controlSize(.large)
            .keyboardShortcut(.defaultAction)
            .disabled(!model.canPress || (!model.isBusy && !microphone && !systemAudio))

            if model.isRecording {
                VStack(spacing: 4) {
                    if microphone { LevelRow(label: "Я", db: recorder.levels[.me] ?? nil) }
                    if systemAudio { LevelRow(label: "Собеседник", db: recorder.levels[.them] ?? nil) }
                }
            }

            ForEach(model.faultList, id: \.self) { text in
                Message(text: text, symbol: "exclamationmark.triangle.fill", color: .orange)
            }
            if let note = model.note {
                Message(text: note, symbol: "info.circle", color: .secondary)
            }
            if let problem = model.problem {
                Message(text: problem, symbol: "xmark.octagon.fill", color: .red)
                if let pane = recorder.missing {
                    HStack {
                        Button("Открыть настройки") { recorder.openSettings(pane) }
                        if pane == .systemAudio {
                            Button("Перезапустить приложение") { recorder.relaunch() }
                        }
                    }
                }
            }
            if !model.result.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    ForEach(model.result, id: \.self) { line in
                        Text(line).font(.callout).fixedSize(horizontal: false, vertical: true)
                    }
                    if let id = model.meetingID {
                        Button("Открыть встречу #\(id)") { recorder.openMeeting(id) }
                    }
                }
            }

            Divider()
            HStack(spacing: 12) {
                Button("Открыть окно") { recorder.openLive() }
                Button("Архив") { recorder.openArchive() }
                Button("База знаний") { recorder.openKB() }
                Spacer()
                Button("Выйти") { NSApp.terminate(nil) }
            }
            .buttonStyle(.link)
        }
        .padding(14)
        .frame(width: 340)
    }
}

/// One channel's loudness, -60...0 dBFS.
struct LevelRow: View {
    let label: String
    let db: Double?

    var body: some View {
        HStack(spacing: 8) {
            Text(label).font(.caption).frame(width: 74, alignment: .leading)
            ProgressView(value: LevelMeter.fraction(db))
                .progressViewStyle(.linear)
                .tint(db == nil ? .secondary : .green)
        }
    }
}

struct Message: View {
    let text: String
    let symbol: String
    let color: Color

    var body: some View {
        Label {
            Text(text).fixedSize(horizontal: false, vertical: true)
        } icon: {
            Image(systemName: symbol).foregroundStyle(color)
        }
        .font(.callout)
    }
}
