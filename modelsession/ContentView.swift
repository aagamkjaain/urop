//
//  ContentView.swift
//  modelsession
//
//  Created by user@89 on 18/11/26.
//
//  Text chat with an on-device barista (Apple Intelligence), plus a
//  one-on-one VOICE mode: tap the mic, speak, your words are transcribed
//  and sent, and the barista's reply is spoken back out loud — then the
//  mic reopens and it's your turn again. Tap the mic while the barista
//  is talking to cut in and speak.
//

import Foundation
import SwiftUI
import FoundationModels

struct ChatMessage: Identifiable, Equatable {
    let id = UUID()
    let isUser: Bool
    var text: String
}

@Observable
final class BaristaChatViewModel {
    private static let instructions = """
    You are a chill barista taking orders at a coffee shop counter.
    Keep every response to 1 short, casual sentence under 15 words.
    Use everyday spoken English like "what size?", "hot or iced?", or "gotchu, coming right up."
    """

    var messages: [ChatMessage] = []
    var inputText: String = ""
    var isTyping: Bool = false
    var errorMessage: String?
    /// Cloud fallback settings (active when a key is set).
    var cloudConfig: CloudBarista.Config = CloudBarista.saved

    let voice = VoiceEngine()

    private var session: LanguageModelSession
    var isVoiceActive = false
    private var isVoiceTurnInFlight = false
    private var queuedVoiceText: String?
    var lastFailedText: String?

    private static func makeSession() -> LanguageModelSession {
        let model = SystemLanguageModel(
            useCase: .general,
            guardrails: .permissiveContentTransformations
        )
        return LanguageModelSession(model: model, instructions: Self.instructions)
    }

    init() {
        self.session = Self.makeSession()
        voice.onFinalTranscript = { [weak self] text in
            self?.baristaHear(text)
        }
        voice.onBaristaFinishedSpeaking = { [weak self] in
            self?.baristaFinishedSpeaking()
        }
        voice.onSilenceTimeout = { [weak self] in
            self?.handleSilenceTimeout()
        }
    }

    func startNewChat() {
        stopVoice()
        session = Self.makeSession()
        messages.removeAll()
        errorMessage = nil
        queuedVoiceText = nil
    }

    // MARK: - Text path

    func sendMessage() async {
        let text = inputText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, !isTyping else { return }

        inputText = ""
        errorMessage = nil
        messages.append(ChatMessage(isUser: true, text: text))
        isTyping = true

        do {
            let reply = try await getReply(for: text)
            messages.append(ChatMessage(isUser: false, text: reply))
            lastFailedText = nil
            if isVoiceActive {
                voice.speak(reply)
            }
        } catch {
            errorMessage = Self.describeError(error)
            lastFailedText = text
        }

        isTyping = false
    }

    // MARK: - Voice path

    /// Opens the mic and starts (or resumes) a one-on-one voice conversation.
    func startVoice() async {
        errorMessage = nil
        await voice.ensureReady()
        guard voice.isReady else {
            errorMessage = voice.notice ?? "Voice isn't available on this device."
            return
        }
        isVoiceActive = true

        if messages.isEmpty {
            // First time: greet them out loud. The mic opens automatically
            // as soon as the greeting finishes (baristaFinishedSpeaking).
            let hello = "Hey! What can I get you?"
            messages.append(ChatMessage(isUser: false, text: hello))
            voice.speak(hello)
        } else {
            // Resuming after the barista went quiet — just keep listening.
            voice.startListening()
            if let notice = voice.notice {
                errorMessage = notice
            }
        }
    }

    /// Cuts in while the barista is speaking and opens the mic immediately.
    func cutIn() {
        isVoiceActive = true
        voice.stopSpeaking()
        voice.startListening(afterDelay: .milliseconds(200))
        if let notice = voice.notice {
            errorMessage = notice
        }
    }

    /// Your words are in. Send them to the model, speak the reply, keep the loop going.
    func baristaHear(_ text: String) {
        guard isVoiceActive else { return }

        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            // You paused without saying anything yet — keep the mic open.
            voice.startListening()
            return
        }

        guard !isVoiceTurnInFlight else {
            // Still busy with a previous turn — queue this one; it runs when that finishes.
            queuedVoiceText = trimmed
            return
        }

        isVoiceTurnInFlight = true
        isTyping = true
        errorMessage = nil
        messages.append(ChatMessage(isUser: true, text: trimmed))

        Task { [weak self] in
            guard let self else { return }
            do {
                let reply = try await self.getReply(for: trimmed)
                self.messages.append(ChatMessage(isUser: false, text: reply))
                self.lastFailedText = nil
                self.isVoiceTurnInFlight = false
                self.isTyping = false
                // Only speak if you're not already talking — you may have cut in.
                if self.isVoiceActive, self.voice.mode != .listening {
                    self.voice.speak(reply)
                }
                self.runQueuedVoiceTurn()
            } catch {
                self.errorMessage = Self.describeError(error)
                self.lastFailedText = trimmed
                self.isVoiceTurnInFlight = false
                self.isTyping = false
                if self.isVoiceActive {
                    self.voice.startListening()
                }
                self.runQueuedVoiceTurn()
            }
        }
    }

    private func runQueuedVoiceTurn() {
        guard let queued = queuedVoiceText else { return }
        queuedVoiceText = nil
        baristaHear(queued)
    }

    /// The barista just finished speaking. If voice mode is on, reopen the mic so you can answer out loud.
    func baristaFinishedSpeaking() {
        guard isVoiceActive, !isVoiceTurnInFlight else { return }
        voice.startListening()
        if let notice = voice.notice {
            errorMessage = notice
        }
    }

    private func handleSilenceTimeout() {
        guard isVoiceActive, !isVoiceTurnInFlight, voice.mode == .idle else { return }
        voice.startListening(afterDelay: .milliseconds(350))
    }

    func stopVoice() {
        isVoiceActive = false
        isVoiceTurnInFlight = false
        queuedVoiceText = nil
        voice.stopSpeaking()
        _ = voice.stopListening()
    }

    /// Prewarms the on-device Apple Intelligence session using FoundationModels' native prewarm API.
    func preloadModel() async {
        session.prewarm()
    }

    /// The user saw an error and wants to try the last message again.
    func retry() async {
        guard let text = lastFailedText, !isTyping else { return }
        errorMessage = nil
        isTyping = true
        do {
            let reply = try await getReply(for: text)
            messages.append(ChatMessage(isUser: false, text: reply))
            lastFailedText = nil
            if isVoiceActive {
                voice.speak(reply)
            }
        } catch {
            errorMessage = Self.describeError(error)
        }
        isTyping = false
    }

    // MARK: - Model

    private static let modelNotReadyRetryDelays: [Duration] = [.seconds(1), .seconds(2), .seconds(3)]

    private static func roleHistory(from messages: [ChatMessage]) -> [(role: String, text: String)] {
        messages.suffix(10).map { ($0.isUser ? "user" : "assistant", $0.text) }
    }

    /// Saves the cloud settings and reloads them into a fresh engine.
    func saveCloudConfig(_ config: CloudBarista.Config) {
        cloudConfig = config
        CloudBarista.save(config)
    }

    private func waitUntilSessionIdle(_ targetSession: LanguageModelSession) async {
        var checks = 0
        while targetSession.isResponding, checks < 30 {
            checks += 1
            try? await Task.sleep(for: .milliseconds(100))
        }
    }

    private func getReply(for text: String) async throws -> String {
        // Only use CloudBarista if the user explicitly configured an API key in Settings.
        if CloudBarista(config: cloudConfig).isEnabled {
            do {
                let history = Self.roleHistory(from: messages)
                return try await CloudBarista(config: cloudConfig)
                    .reply(to: history, instructions: Self.instructions)
            } catch {
                if SystemLanguageModel.default.availability != .available {
                    throw CloudReplyError(message: "Cloud barista failed: \(Self.cloudErrorMessage(error))")
                }
            }
        }

        var lastError: Error?

        // Primary: on-device Apple Intelligence LanguageModelSession.
        for (attempt, delay) in Self.modelNotReadyRetryDelays.enumerated() {
            do {
                await waitUntilSessionIdle(session)
                let response = try await session.respond(to: text)
                lastError = nil
                return response.content.trimmingCharacters(in: .whitespacesAndNewlines)
            } catch {
                lastError = error
                let isStillWarmingUp = Self.isModelNotReadyError(error)
                guard isStillWarmingUp, attempt < Self.modelNotReadyRetryDelays.count - 1 else {
                    break
                }
                session = Self.makeSession()
                try? await Task.sleep(for: delay)
            }
        }

        // Fallback: fresh on-device LanguageModelSession carrying the recent conversation in the prompt.
        do {
            let model = SystemLanguageModel(
                useCase: .general,
                guardrails: .permissiveContentTransformations
            )
            let fallbackSession = LanguageModelSession(model: model)
            let history = messages.suffix(8)
                .map { "\(ChatMessageRole.label(for: $0)): \($0.text)" }
                .joined(separator: "\n")
            let prompt = """
            \(Self.instructions)

            Recent conversation between the customer and the barista:
            \(history)

            Reply as the barista, in one short, casual sentence (under 15 words), to the customer's last line.
            """
            let response = try await fallbackSession.respond(to: prompt)
            session = fallbackSession
            return response.content.trimmingCharacters(in: .whitespacesAndNewlines)
        } catch {
            lastError = error
        }

        throw lastError ?? CancellationError()
    }

    private static func describeError(_ error: any Error) -> String {
        if let cloudError = error as? CloudReplyError {
            return cloudError.message
        }

        if let nestedMessage = describeNestedFailure(error) {
            return nestedMessage
        }

        switch SystemLanguageModel.default.availability {
        case .unavailable(.deviceNotEligible):
            return "Apple Intelligence isn't supported on this device/simulator."
        case .unavailable(.appleIntelligenceNotEnabled):
            return "Apple Intelligence is turned off. Enable it in Settings > Apple Intelligence & Siri."
        case .unavailable(.modelNotReady):
            return "The on-device Apple Intelligence model is still downloading or warming up."
        case .unavailable:
            return "The on-device Apple Intelligence model is currently unavailable."
        case .available:
            break
        }

        if let genError = error as? LanguageModelSession.GenerationError {
            switch genError {
            case .assetsUnavailable(let ctx):
                return "Model assets unavailable: \(ctx.debugDescription)"
            case .guardrailViolation(let ctx):
                return "Guardrail blocked response: \(ctx.debugDescription)"
            case .refusal(_, let ctx):
                return "Model refused prompt: \(ctx.debugDescription)"
            case .concurrentRequests(let ctx):
                return "Model busy: \(ctx.debugDescription)"
            case .exceededContextWindowSize:
                return "Conversation reached context limit — tap reset to start a fresh order."
            case .unsupportedLanguageOrLocale(let ctx):
                return "Unsupported language/locale: \(ctx.debugDescription)"
            case .unsupportedGuide(let ctx):
                return "Unsupported guide: \(ctx.debugDescription)"
            case .decodingFailure(let ctx):
                return "Decoding error: \(ctx.debugDescription)"
            case .rateLimited(let ctx):
                return "Rate limited: \(ctx.debugDescription)"
            @unknown default:
                return String(describing: genError)
            }
        }

        return String(describing: error)
    }

    /// Unwraps FoundationModels' nested error chain and turns known infra failures into
    /// actionable messages. Returns nil when nothing specific was found, so the caller
    /// falls back to the standard handling.
    private static func describeNestedFailure(_ error: any Error) -> String? {
        if isModelNotReadyError(error) {
            return "The on-device Apple Intelligence models aren't ready yet (still downloading, or the model manager needs a moment). I'll retry automatically — if it keeps failing, check Settings > Apple Intelligence & Siri, free up some storage, or turn off Low Power Mode."
        }
        return nil
    }

    /// One-line description of a cloud call failure.
    private static func cloudErrorMessage(_ error: any Error) -> String {
        if let message = (error as? LocalizedError)?.errorDescription {
            return message
        }
        return (error as NSError).localizedDescription
    }

    /// True when the failure is the "models not ready yet" class — worth waiting a
    /// few seconds and retrying. Walks the full nested error chain, including the
    /// multiple-underlying-errors list FoundationModels wraps things in.
    private static func isModelNotReadyError(_ error: any Error) -> Bool {
        let chain = errorChain(error).map { $0 as NSError }
        let domains = Set(chain.map(\.domain))
        let codes = Set(chain.map(\.code))
        return domains.contains("com.apple.SensitiveContentAnalysisML")
            || domains.contains("ModelManagerServices.ModelManagerError")
            || domains.contains("com.apple.FMFoundationModelManager")
            || codes.contains(1026)
    }

    private static func errorChain(_ error: any Error) -> [any Error] {
        var chain: [any Error] = []
        // (error, depth) — depth-bounded so a pathological cycle can't spin forever.
        var queue: [(any Error, Int)] = [(error, 0)]
        while let (current, depth) = queue.popLast() {
            chain.append(current)
            guard depth < 8 else { continue }
            for underlying in underlyingErrors(of: current) {
                queue.append((underlying, depth + 1))
            }
        }
        return chain
    }

    private static func underlyingErrors(of error: any Error) -> [any Error] {
        // Bridging to NSError exposes both underlying-error keys reliably.
        let ns = error as NSError
        var result: [any Error] = []
        if let single = ns.userInfo[NSUnderlyingErrorKey] as? Error {
            result.append(single)
        }
        if let multiple = ns.userInfo[NSMultipleUnderlyingErrorsKey] as? [any Error] {
            result.append(contentsOf: multiple)
        } else if let multiple = ns.userInfo[NSMultipleUnderlyingErrorsKey] as? [NSError] {
            result.append(contentsOf: multiple)
        }
        return result
    }
}

private enum ChatMessageRole {
    static func label(for message: ChatMessage) -> String {
        message.isUser ? "Customer" : "Barista"
    }
}

/// Thrown when the cloud barista fails and there's no on-device fallback.
struct CloudReplyError: Error {
    let message: String
}

struct ContentView: View {
    @State private var viewModel = BaristaChatViewModel()
    @State private var showingCloudSettings = false
    @FocusState private var isInputFocused: Bool

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(spacing: 10) {
                            ForEach(viewModel.messages) { message in
                                MessageRow(message: message)
                                    .id(message.id)
                            }

                            if viewModel.isTyping {
                                HStack {
                                    TypingBubble()
                                    Spacer()
                                }
                                .id("typing-indicator")
                            }

                            if let errorMessage = viewModel.errorMessage {
                                VStack(spacing: 8) {
                                    Text(errorMessage)
                                        .font(.caption)
                                        .foregroundStyle(.red)
                                        .multilineTextAlignment(.center)
                                    if viewModel.lastFailedText != nil {
                                        Button("Try again") {
                                            Task { await viewModel.retry() }
                                        }
                                        .font(.caption.bold())
                                        .buttonStyle(.bordered)
                                        .tint(.brown)
                                    }
                                }
                                .padding(.top, 8)
                            }
                        }
                        .padding(.horizontal, 16)
                        .padding(.vertical, 12)
                    }
                    .scrollDismissesKeyboard(.interactively)
                    .onChange(of: viewModel.messages.count) {
                        if let lastID = viewModel.messages.last?.id {
                            withAnimation(.easeOut(duration: 0.2)) {
                                proxy.scrollTo(lastID, anchor: .bottom)
                            }
                        }
                    }
                }

                Divider()

                if viewModel.isVoiceActive || viewModel.voice.notice != nil {
                    VoiceStatusBanner(
                        mode: viewModel.voice.mode,
                        liveTranscript: viewModel.voice.liveTranscript,
                        audioLevel: viewModel.voice.audioLevel,
                        isThinking: viewModel.isTyping,
                        notice: viewModel.voice.notice,
                        onStop: { viewModel.stopVoice() }
                    )
                    Divider()
                }

                HStack(alignment: .bottom, spacing: 10) {
                    // Mic button — start / send what you said / cut in
                    Button {
                        handleMicTap()
                    } label: {
                        MicButton(mode: viewModel.voice.mode, isVoiceActive: viewModel.isVoiceActive)
                    }
                    .disabled(viewModel.isTyping && !viewModel.isVoiceActive)

                    TextField("Say hey or order a drink...", text: $viewModel.inputText, axis: .vertical)
                        .lineLimit(1...3)
                        .focused($isInputFocused)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 9)
                        .background(
                            RoundedRectangle(cornerRadius: 20, style: .continuous)
                                .fill(Color(.secondarySystemBackground))
                        )
                        .onSubmit {
                            Task {
                                await viewModel.sendMessage()
                            }
                        }

                    Button {
                        Task {
                            await viewModel.sendMessage()
                        }
                    } label: {
                        Image(systemName: "arrow.up.circle.fill")
                            .font(.system(size: 32))
                            .foregroundStyle(canSend ? Color.brown : Color.gray.opacity(0.4))
                    }
                    .disabled(!canSend)
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
                .background(Color(.systemBackground))
            }
            .navigationTitle("Barista")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    HStack(spacing: 16) {
                        Button {
                            showingCloudSettings = true
                        } label: {
                            Image(systemName: viewModel.cloudConfig.apiKey.isEmpty ? "gearshape" : "gearshape.fill")
                                .foregroundStyle(viewModel.cloudConfig.apiKey.isEmpty ? Color.primary : Color.brown)
                        }
                        .disabled(viewModel.isTyping)

                        Button {
                            viewModel.startNewChat()
                        } label: {
                            Image(systemName: "arrow.counterclockwise")
                        }
                        .tint(.brown)
                        .disabled(viewModel.isTyping)
                    }
                }
            }
            .sheet(isPresented: $showingCloudSettings) {
                CloudSettingsSheet(
                    config: $viewModel.cloudConfig,
                    onSave: { viewModel.saveCloudConfig($0) }
                )
                .presentationDetents([.medium, .large])
            }
            .onAppear {
                // Pre-load the on-device model so the first voice turn is fast.
                Task { await viewModel.preloadModel() }
            }
        }
    }

    private func handleMicTap() {
        switch viewModel.voice.mode {
        case .idle:
            if viewModel.isVoiceActive {
                viewModel.stopVoice()
            } else {
                // Start (or resume) the voice conversation.
                Task { await viewModel.startVoice() }
            }
        case .listening:
            // If you've spoken words, send them right away; otherwise end voice mode.
            let heard = viewModel.voice.stopListening()
            if !heard.isEmpty {
                viewModel.baristaHear(heard)
            } else {
                viewModel.stopVoice()
            }
        case .speaking:
            // Cut in: stop the barista mid-sentence and start talking yourself.
            viewModel.cutIn()
        }
    }

    private var canSend: Bool {
        !viewModel.inputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && !viewModel.isTyping
    }
}

// MARK: - Voice status banner & Mic button

private struct VoiceStatusBanner: View {
    let mode: VoiceEngine.Mode
    let liveTranscript: String
    let audioLevel: Float
    let isThinking: Bool
    let notice: String?
    var onStop: () -> Void

    var body: some View {
        HStack(spacing: 10) {
            if mode == .listening {
                HStack(spacing: 2) {
                    ForEach(0..<4, id: \.self) { idx in
                        let threshold = Float(idx) * 0.22
                        let active = audioLevel > threshold
                        RoundedRectangle(cornerRadius: 1.5)
                            .fill(active ? Color.green : Color.gray.opacity(0.35))
                            .frame(width: 3, height: active ? CGFloat(8 + idx * 3) : 6)
                    }
                }
                .animation(.easeOut(duration: 0.08), value: audioLevel)
            } else {
                Circle()
                    .fill(indicatorColor)
                    .frame(width: 10, height: 10)
            }

            VStack(alignment: .leading, spacing: 2) {
                Text(statusTitle)
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.primary)

                if let notice, !notice.isEmpty {
                    Text(notice)
                        .font(.caption2)
                        .foregroundStyle(.red)
                } else if !liveTranscript.isEmpty {
                    Text("\"\(liveTranscript)\"")
                        .font(.caption)
                        .foregroundStyle(.brown)
                        .lineLimit(2)
                }
            }

            Spacer()

            Button("End Voice") {
                onStop()
            }
            .font(.caption.weight(.semibold))
            .buttonStyle(.bordered)
            .tint(.brown)
            .controlSize(.mini)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 8)
        .background(Color(.secondarySystemBackground).opacity(0.6))
    }

    private var indicatorColor: Color {
        switch mode {
        case .listening:
            return .green
        case .speaking:
            return .brown
        case .idle:
            return isThinking ? .orange : .gray
        }
    }

    private var statusTitle: String {
        switch mode {
        case .listening:
            return liveTranscript.isEmpty ? "Listening — speak your order..." : "Hearing you (pause to send, or tap mic)..."
        case .speaking:
            return "Barista is speaking — tap mic to cut in"
        case .idle:
            return isThinking ? "Barista is thinking..." : "Voice mode active"
        }
    }
}

private struct MicButton: View {
    let mode: VoiceEngine.Mode
    var isVoiceActive: Bool = false

    var body: some View {
        ZStack {
            Circle()
                .fill(circleColor)
                .frame(width: 44, height: 44)
                .shadow(color: shadowColor, radius: listening ? 10 : 0, y: 2)

            Image(systemName: iconName)
                .font(.system(size: 20, weight: .semibold))
                .foregroundStyle(.white)
        }
        .animation(.easeInOut(duration: 0.2), value: mode)
        .accessibilityLabel(accessibilityLabel)
    }

    private var listening: Bool { mode == .listening }
    private var speaking: Bool { mode == .speaking }

    private var iconName: String {
        speaking ? "stop.circle.fill" : "mic.circle.fill"
    }
    private var circleColor: Color {
        speaking ? .red : (listening ? .brown : .gray.opacity(0.5))
    }
    private var shadowColor: Color {
        listening ? .brown : .clear
    }
    private var accessibilityLabel: String {
        speaking ? "Stop the barista and speak" : (listening ? "Send what you said" : "Start talking to the barista")
    }
}

private struct MessageRow: View {
    let message: ChatMessage

    var body: some View {
        HStack {
            if message.isUser {
                Spacer(minLength: 60)
            }

            Text(message.text)
                .font(.body)
                .foregroundStyle(message.isUser ? .white : .primary)
                .padding(.horizontal, 14)
                .padding(.vertical, 10)
                .background(
                    RoundedRectangle(cornerRadius: 18, style: .continuous)
                        .fill(message.isUser ? Color.brown : Color(.secondarySystemBackground))
                )

            if !message.isUser {
                Spacer(minLength: 60)
            }
        }
    }
}

private struct TypingBubble: View {
    var body: some View {
        HStack(spacing: 6) {
            ProgressView()
                .scaleEffect(0.8)
            Text("...")
                .font(.subheadline)
                .foregroundStyle(.secondary)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(
            RoundedRectangle(cornerRadius: 18, style: .continuous)
                .fill(Color(.secondarySystemBackground))
        )
    }
}

// MARK: - Cloud settings

/// Where on-device Apple Intelligence can't run (like the simulator),
/// point the barista at any OpenAI-compatible API instead.
private struct CloudSettingsSheet: View {
    @Binding var config: CloudBarista.Config
    var onSave: (CloudBarista.Config) -> Void

    @State private var draft: CloudBarista.Config = CloudBarista.saved
    @State private var isTesting = false
    @State private var testResult: String?

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    TextField("API key", text: $draft.apiKey)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                        .privacySensitive()
                } header: {
                    Text("API key")
                } footer: {
                    Text("For local servers (Ollama, LM Studio) you can leave this blank.")
                        .font(.caption)
                }

                Section {
                    TextField("Base URL", text: $draft.baseURL)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                    TextField("Model", text: $draft.model)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                } header: {
                    Text("Endpoint")
                } footer: {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("Any OpenAI-compatible /chat/completions endpoint works:")
                            .font(.caption)
                        Label("OpenAI: https://api.openai.com/v1 — gpt-4o-mini", systemImage: "cloud")
                        Label("Ollama: http://localhost:11434/v1 — llama3", systemImage: "cylinder")
                        Label("OpenRouter: https://openrouter.ai/api/v1", systemImage: "globe")
                    }
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                }

                Section {
                    Button {
                        testConnection()
                    } label: {
                        HStack {
                            Text(isTesting ? "Testing..." : "Test connection")
                            Spacer()
                            if let testResult {
                                Image(systemName: testResult.hasPrefix("✓") ? "checkmark.circle.fill" : "xmark.circle.fill")
                                    .foregroundStyle(testResult.hasPrefix("✓") ? .green : .red)
                            }
                        }
                    }
                    .disabled(isTesting)

                    if let testResult {
                        Text(testResult)
                            .font(.caption)
                            .foregroundStyle(testResult.hasPrefix("✓") ? .green : .red)
                    }
                }
            }
            .navigationTitle("Cloud barista")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") {
                        draft = CloudBarista.saved
                        testResult = nil
                    }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Save") {
                        config = draft
                        onSave(draft)
                    }
                }
            }
            .onAppear {
                draft = CloudBarista.saved
            }
        }
    }

    private func testConnection() {
        isTesting = true
        testResult = nil
        let candidate = CloudBarista(config: draft)
        Task {
            do {
                let reply = try await candidate.reply(
                    to: [
                        ("user", "What's a good drink for a hot day?"),
                    ],
                    instructions: "Reply in one short, casual sentence (under 10 words) as a coffee shop barista."
                )
                testResult = "✓ Connected — the barista said: \(String(reply.prefix(60)))"
            } catch {
                testResult = "✕ \(cloudFailureMessage(error))"
            }
            isTesting = false
        }
    }

    private func cloudFailureMessage(_ error: any Error) -> String {
        if let message = (error as? LocalizedError)?.errorDescription {
            return message
        }
        return String(describing: error)
    }
}

#Preview {
    ContentView()
}
