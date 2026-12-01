//
//  PictureTalkView.swift
//  modelsession
//
//  Created by user@89 on 19/11/26.
//

import SwiftUI
import UIKit

struct PictureTalkView: View {
    @State private var viewModel = PictureTalkViewModel()
    @State private var showSettings = false
    @State private var showHistory = false
    @State private var showRefineSearch = false
    @State private var expandedHints: Set<Int> = []

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    if let banner = viewModel.availabilityBanner {
                        infoBanner(banner, icon: "cpu", tint: .orange)
                    }

                    if !viewModel.isProviderConfigured {
                        infoBanner(
                            "Add a free Pexels or Unsplash API key in Settings (gear icon) to load photos.",
                            icon: "key.fill",
                            tint: .blue
                        )
                    }

                    topicSection
                    photoCardSection

                    if viewModel.sceneUnderstanding != nil || viewModel.isAnalyzingScene {
                        sceneConfirmationSection
                    }

                    therapyControlsSection
                    questionsSection

                    if !viewModel.questions.isEmpty {
                        sessionNotesAndExportSection
                    }
                }
                .padding(16)
            }
            .background(Color(.systemGroupedBackground))
            .navigationTitle("PictureTalk")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItemGroup(placement: .topBarTrailing) {
                    Button {
                        showHistory = true
                    } label: {
                        Image(systemName: "clock.arrow.circlepath")
                    }
                    .accessibilityLabel("Session History")

                    Button {
                        showSettings = true
                    } label: {
                        Image(systemName: "gearshape")
                    }
                    .accessibilityLabel("PictureTalk Settings")
                }
            }
            .sheet(isPresented: $showSettings) {
                PictureTalkSettingsSheet(viewModel: viewModel) {
                    if viewModel.photos.isEmpty && viewModel.isProviderConfigured {
                        Task { await viewModel.searchAndLoadFirstPhoto() }
                    }
                }
            }
            .sheet(isPresented: $showHistory) {
                SessionHistorySheet(store: viewModel.sessionStore)
            }
            .task {
                if viewModel.photos.isEmpty && viewModel.isProviderConfigured {
                    await viewModel.searchAndLoadFirstPhoto()
                }
            }
        }
    }

    // MARK: - Topic & Search

    private var topicSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("TOPIC")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                Spacer()
                Button(showRefineSearch ? "Hide Search" : "Refine search") {
                    withAnimation { showRefineSearch.toggle() }
                }
                .font(.caption.weight(.semibold))
            }

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    ForEach(PhotoTopic.allCases) { topic in
                        let selected = viewModel.selectedTopic == topic && viewModel.customQuery.isEmpty
                        Button {
                            viewModel.selectedTopic = topic
                            viewModel.customQuery = ""
                            Task { await viewModel.searchAndLoadFirstPhoto() }
                        } label: {
                            Text(topic.displayTitle)
                                .font(.subheadline.weight(.medium))
                                .padding(.horizontal, 12)
                                .padding(.vertical, 8)
                                .foregroundStyle(selected ? .white : .primary)
                                .background(
                                    Capsule()
                                        .fill(selected ? Color.accentColor : Color(.secondarySystemGroupedBackground))
                                )
                        }
                        .buttonStyle(.plain)
                    }
                }
            }

            if showRefineSearch {
                HStack(spacing: 8) {
                    TextField("Search safe topic (e.g. baking cookies)...", text: $viewModel.customQuery)
                        .textFieldStyle(.roundedBorder)
                        .submitLabel(.search)
                        .onSubmit {
                            Task { await viewModel.searchAndLoadFirstPhoto() }
                        }

                    Button("Search") {
                        Task { await viewModel.searchAndLoadFirstPhoto() }
                    }
                    .buttonStyle(.borderedProminent)
                }
            }
        }
        .padding(14)
        .background(RoundedRectangle(cornerRadius: 16, style: .continuous).fill(Color(.systemBackground)))
    }

    // MARK: - Photo Card

    private var photoCardSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            if viewModel.isLoadingPhoto {
                ZStack {
                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .fill(Color(.secondarySystemBackground))
                        .frame(height: 220)
                    ProgressView("Loading photo...")
                }
            } else if let data = viewModel.currentImageData, let uiImage = UIImage(data: data) {
                Image(uiImage: uiImage)
                    .resizable()
                    .scaledToFit()
                    .frame(maxWidth: .infinity)
                    .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                    .accessibilityLabel(viewModel.sceneUnderstanding?.summary ?? viewModel.currentPhoto?.altText ?? "Therapy photograph")

                if let photo = viewModel.currentPhoto {
                    HStack {
                        if let url = photo.photographerURL {
                            Link("Photo by \(photo.photographer) (\(photo.providerName))", destination: url)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        } else {
                            Text("Photo by \(photo.photographer) (\(photo.providerName))")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                    }
                }
            } else {
                VStack(spacing: 10) {
                    Image(systemName: "photo.on.rectangle.angled")
                        .font(.largeTitle)
                        .foregroundStyle(.secondary)
                    Text(viewModel.photoError ?? "Tap Load Photo to start a PictureTalk session.")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                }
                .frame(maxWidth: .infinity)
                .frame(height: 180)
                .background(RoundedRectangle(cornerRadius: 14, style: .continuous).fill(Color(.secondarySystemBackground)))
            }

            HStack(spacing: 10) {
                Button {
                    Task { await viewModel.nextPhoto() }
                } label: {
                    Label("Next photo", systemImage: "arrow.right.circle.fill")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .disabled(viewModel.isLoadingPhoto || !viewModel.isProviderConfigured)

                Button {
                    withAnimation { showRefineSearch = true }
                } label: {
                    Label("Refine search", systemImage: "magnifyingglass")
                }
                .buttonStyle(.bordered)
            }
        }
        .padding(14)
        .background(RoundedRectangle(cornerRadius: 16, style: .continuous).fill(Color(.systemBackground)))
    }

    // MARK: - Clinician Confirm Scene Step

    private var sceneConfirmationSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label("Clinician: Confirm Scene", systemImage: "checkmark.shield")
                    .font(.headline)
                Spacer()
                if viewModel.isAnalyzingScene {
                    ProgressView()
                        .scaleEffect(0.85)
                }
            }

            if let scene = viewModel.sceneUnderstanding {
                TextField(
                    "Scene summary",
                    text: Binding(
                        get: { viewModel.sceneUnderstanding?.summary ?? "" },
                        set: { viewModel.sceneUnderstanding?.summary = $0 }
                    ),
                    axis: .vertical
                )
                .font(.subheadline)
                .padding(10)
                .background(RoundedRectangle(cornerRadius: 10).fill(Color(.secondarySystemBackground)))

                Text("Action guess: \(scene.likelyAction)")
                    .font(.caption)
                    .foregroundStyle(.secondary)

                Text("Detected Objects (tap × to remove)")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)

                FlowTagsView(items: scene.keyObjects) { index in
                    viewModel.removeKeyObject(at: index)
                }

                HStack(spacing: 8) {
                    TextField("Add missed object...", text: $viewModel.newObjectDraft)
                        .textFieldStyle(.roundedBorder)
                    Button("Add") {
                        viewModel.addKeyObject()
                    }
                    .buttonStyle(.bordered)
                    .disabled(viewModel.newObjectDraft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }

                Button {
                    Task { await viewModel.confirmSceneAndGenerate() }
                } label: {
                    Label(
                        viewModel.isSceneConfirmed ? "Regenerate Questions" : "Confirm Scene & Generate Questions",
                        systemImage: "sparkles"
                    )
                    .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .tint(viewModel.isSceneConfirmed ? .teal : .accentColor)
                .disabled(viewModel.isAnalyzingScene || viewModel.isGeneratingQuestions)
            }
        }
        .padding(14)
        .background(RoundedRectangle(cornerRadius: 16, style: .continuous).fill(Color(.systemBackground)))
    }

    // MARK: - Therapy Mode & Level Controls

    private var therapyControlsSection: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("THERAPY MODE & LEVEL")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)

            Picker("Therapy Mode", selection: $viewModel.selectedMode) {
                ForEach(TherapyMode.allCases) { mode in
                    Text(mode.rawValue).tag(mode)
                }
            }
            .pickerStyle(.segmented)
            .onChange(of: viewModel.selectedMode) {
                Task { await viewModel.generateQuestions() }
            }

            HStack {
                Picker("Level", selection: $viewModel.selectedLevel) {
                    ForEach(QuestionLevel.allCases) { level in
                        Text(level.shortTitle).tag(level)
                    }
                }
                .pickerStyle(.segmented)
                .onChange(of: viewModel.selectedLevel) {
                    Task { await viewModel.generateQuestions() }
                }

                Button("Auto-suggest") {
                    viewModel.autoSuggestLevel()
                }
                .font(.caption.weight(.semibold))
                .buttonStyle(.bordered)
            }

            Text(viewModel.selectedLevel.description)
                .font(.caption)
                .foregroundStyle(.secondary)

            switch viewModel.selectedMode {
            case .language:
                Picker("Target", selection: $viewModel.languageTarget) {
                    ForEach(LanguageTarget.allCases) { target in
                        Text(target.rawValue).tag(target)
                    }
                }
                .pickerStyle(.menu)
                .onChange(of: viewModel.languageTarget) {
                    Task { await viewModel.generateQuestions() }
                }

            case .stuttering:
                VStack(alignment: .leading, spacing: 8) {
                    Picker("Utterance Length", selection: $viewModel.utteranceLength) {
                        ForEach(UtteranceLength.allCases) { length in
                            Text(length.rawValue).tag(length)
                        }
                    }
                    .pickerStyle(.segmented)
                    .onChange(of: viewModel.utteranceLength) {
                        Task { await viewModel.generateQuestions() }
                    }

                    Toggle("Show easy onset / slow rate reminder", isOn: $viewModel.showEasyOnsetChip)
                        .font(.caption)

                    if viewModel.showEasyOnsetChip {
                        Label("Take your time — easy onset & slow, smooth rate (no timers)", systemImage: "tortoise.fill")
                            .font(.caption)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 6)
                            .background(Capsule().fill(Color.teal.opacity(0.14)))
                            .foregroundStyle(.teal)
                    }
                }

            case .speechSound:
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        TextField("Target sound (e.g. s, sh, r, l)", text: $viewModel.targetSpeechSound)
                            .textFieldStyle(.roundedBorder)
                            .textInputAutocapitalization(.never)
                        Button("Apply") {
                            Task { await viewModel.generateQuestions() }
                        }
                        .buttonStyle(.borderedProminent)
                    }

                    if !viewModel.suggestedSpeechWords.isEmpty {
                        Text("Suggested photo words: \(viewModel.suggestedSpeechWords.joined(separator: ", "))")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
            }
        }
        .padding(14)
        .background(RoundedRectangle(cornerRadius: 16, style: .continuous).fill(Color(.systemBackground)))
    }

    // MARK: - Questions

    private var questionsSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("PRACTICE QUESTIONS")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                Spacer()
                if viewModel.isGeneratingQuestions {
                    ProgressView()
                        .scaleEffect(0.85)
                }
            }

            Button {
                Task { await viewModel.confirmSceneAndGenerate() }
            } label: {
                Label(
                    viewModel.questions.isEmpty ? "Generate Questions" : "Regenerate Questions",
                    systemImage: "sparkles"
                )
                .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .disabled(viewModel.currentImageData == nil || viewModel.isAnalyzingScene || viewModel.isGeneratingQuestions)

            if viewModel.questions.isEmpty && !viewModel.isGeneratingQuestions {
                Text(
                    viewModel.currentImageData == nil
                        ? "Load a photo above first, then tap Generate Questions."
                        : "Review the scene above or tap Generate Questions to start."
                )
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .padding(.vertical, 8)
            }

            ForEach(Array(viewModel.questions.enumerated()), id: \.offset) { index, question in
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Text("L\(question.level) • \(question.targetFocus)")
                            .font(.caption.weight(.semibold))
                            .padding(.horizontal, 8)
                            .padding(.vertical, 4)
                            .background(Capsule().fill(Color.accentColor.opacity(0.14)))
                            .foregroundStyle(Color.accentColor)

                        Spacer()

                        Button {
                            viewModel.speak(question.text)
                        } label: {
                            Label("Read aloud", systemImage: "speaker.wave.2.fill")
                                .font(.caption)
                        }
                        .buttonStyle(.bordered)
                    }

                    Text(question.text)
                        .font(.title3.weight(.semibold))
                        .foregroundStyle(.primary)
                        .fixedSize(horizontal: false, vertical: true)

                    DisclosureGroup(
                        isExpanded: Binding(
                            get: { expandedHints.contains(index) },
                            set: { isOpen in
                                if isOpen { expandedHints.insert(index) }
                                else { expandedHints.remove(index) }
                            }
                        )
                    ) {
                        Text(question.expectedAnswerHint)
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                            .padding(.top, 4)
                    } label: {
                        Text("Clinician Answer Hint")
                            .font(.caption.weight(.medium))
                            .foregroundStyle(.secondary)
                    }

                    HStack(spacing: 8) {
                        ForEach(QuestionOutcome.allCases) { outcome in
                            let selected = viewModel.tallies[index] == outcome
                            Button {
                                viewModel.recordTally(index: index, outcome: outcome)
                            } label: {
                                Text(outcome.rawValue)
                                    .font(.caption.weight(.semibold))
                                    .frame(maxWidth: .infinity)
                                    .padding(.vertical, 7)
                                    .foregroundStyle(selected ? .white : .primary)
                                    .background(
                                        RoundedRectangle(cornerRadius: 8, style: .continuous)
                                            .fill(selected ? outcomeColor(outcome) : Color(.secondarySystemBackground))
                                    )
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }
                .padding(14)
                .background(RoundedRectangle(cornerRadius: 16, style: .continuous).fill(Color(.systemBackground)))
            }
        }
    }

    // MARK: - Notes & PDF Export

    private var sessionNotesAndExportSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("SESSION NOTES & EXPORT")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)

            TextField("Clinician notes...", text: $viewModel.sessionNotes, axis: .vertical)
                .lineLimit(2...5)
                .padding(10)
                .background(RoundedRectangle(cornerRadius: 10).fill(Color(.secondarySystemBackground)))
                .onChange(of: viewModel.sessionNotes) {
                    viewModel.saveNotes()
                }

            HStack {
                Button {
                    viewModel.prepareExportPDF()
                } label: {
                    Label("Prepare PDF Summary", systemImage: "doc.richtext")
                }
                .buttonStyle(.bordered)

                Spacer()

                if let pdfURL = viewModel.exportedPDFURL {
                    ShareLink(item: pdfURL) {
                        Label("Share PDF", systemImage: "square.and.arrow.up")
                    }
                    .buttonStyle(.borderedProminent)
                }
            }
        }
        .padding(14)
        .background(RoundedRectangle(cornerRadius: 16, style: .continuous).fill(Color(.systemBackground)))
    }

    // MARK: - Helpers

    private func infoBanner(_ text: String, icon: String, tint: Color) -> some View {
        HStack(spacing: 8) {
            Image(systemName: icon)
                .foregroundStyle(tint)
            Text(text)
                .font(.caption)
                .foregroundStyle(.primary)
            Spacer()
        }
        .padding(12)
        .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(tint.opacity(0.14)))
    }

    private func outcomeColor(_ outcome: QuestionOutcome) -> Color {
        switch outcome {
        case .correct: return .green
        case .withCue: return .orange
        case .notYet: return .red
        }
    }
}

// MARK: - Supporting Subviews

private struct FlowTagsView: View {
    let items: [String]
    let onRemove: (Int) -> Void

    var body: some View {
        LazyVGrid(columns: [GridItem(.adaptive(minimum: 100), spacing: 8)], alignment: .leading, spacing: 8) {
            ForEach(Array(items.enumerated()), id: \.offset) { index, item in
                HStack(spacing: 4) {
                    Text(item)
                        .font(.caption)
                        .lineLimit(1)
                    Button {
                        onRemove(index)
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .font(.caption)
                    }
                    .accessibilityLabel("Remove \(item)")
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(Capsule().fill(Color(.secondarySystemBackground)))
            }
        }
    }
}

private struct PictureTalkSettingsSheet: View {
    @Bindable var viewModel: PictureTalkViewModel
    var onSaveKeys: () -> Void = {}
    @Environment(\.dismiss) private var dismiss

    @State private var pexelsKey: String = APIKeyConfig.pexelsAPIKey
    @State private var unsplashKey: String = APIKeyConfig.unsplashAccessKey

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    SecureField("Pexels API Key (Optional)", text: $pexelsKey)
                    SecureField("Unsplash Access Key", text: $unsplashKey)
                } header: {
                    Text("Image API Keys")
                } footer: {
                    Text("Keys can be injected via Secrets.xcconfig / Info.plist or entered here for testing. Production builds should proxy requests through a backend server.")
                }

                Section("On-Device AI & Accessibility") {
                    Toggle("Disable On-Device AI (Use Template Fallback)", isOn: $viewModel.isAIDisabled)
                    Toggle("Enable Haptics", isOn: $viewModel.hapticsEnabled)
                }
            }
            .navigationTitle("PictureTalk Settings")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Save") {
                        APIKeyConfig.setTestingOverrides(pexels: pexelsKey, unsplash: unsplashKey)
                        dismiss()
                        onSaveKeys()
                    }
                }
            }
        }
    }
}

private struct SessionHistorySheet: View {
    let store: SessionStore
    @Environment(\.dismiss) private var dismiss
    @State private var sessions: [TherapySessionRecord] = []

    var body: some View {
        NavigationStack {
            List {
                if sessions.isEmpty {
                    Text("No saved therapy sessions yet.")
                        .foregroundStyle(.secondary)
                } else {
                    ForEach(sessions, id: \.id) { session in
                        VStack(alignment: .leading, spacing: 4) {
                            HStack {
                                Text(session.topic.capitalized)
                                    .font(.headline)
                                Spacer()
                                Text("L\(session.level) • \(session.modeRaw)")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                            Text(session.sceneSummary)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            let correctCount = session.entries.filter { $0.outcomeRaw == QuestionOutcome.correct.rawValue }.count
                            Text("\(correctCount)/\(session.entries.count) correct • \(session.date.formatted(date: .abbreviated, time: .shortened))")
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        }
                        .padding(.vertical, 4)
                    }
                }
            }
            .navigationTitle("Session History")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
            .onAppear {
                sessions = store.fetchRecentSessions()
            }
        }
    }
}

#Preview {
    PictureTalkView()
}
