//
//  PictureTalkViewModel.swift
//  modelsession
//
//  Created by user@89 on 19/11/26.
//

import Foundation
import SwiftUI
import AVFoundation

@Observable
@MainActor
final class PictureTalkViewModel {
    // Dependencies
    private let imageProvider: any ImageProvider
    private let sceneAnalyzer: SceneAnalyzer
    private let questionGenerator: QuestionGenerator
    let sessionStore: SessionStore
    private let speechSynthesizer = AVSpeechSynthesizer()

    // Search & Photo State
    var selectedTopic: PhotoTopic = .childPlaying
    var customQuery: String = ""
    var currentPage: Int = 1
    var photos: [PhotoAsset] = []
    var currentPhotoIndex: Int = 0
    var currentImageData: Data?
    var isLoadingPhoto: Bool = false
    var photoError: String?

    // Stage A & B Scene State
    var sceneFacts: SceneFacts?
    var sceneUnderstanding: SceneUnderstanding?
    var isAnalyzingScene: Bool = false
    var isSceneConfirmed: Bool = false
    var newObjectDraft: String = ""

    // Therapy & Question Controls
    var selectedMode: TherapyMode = .language {
        didSet {
            if selectedMode == .stuttering {
                selectedLevel = .level1
            }
        }
    }
    var selectedLevel: QuestionLevel = .level1
    var languageTarget: LanguageTarget = .general
    var utteranceLength: UtteranceLength = .phrase
    var showEasyOnsetChip: Bool = true
    var targetSpeechSound: String = "s"
    var suggestedSpeechWords: [String] = []

    // Questions & Session Tally
    var questions: [GradedQuestion] = []
    var isGeneratingQuestions: Bool = false
    var usedTemplateFallback: Bool = false
    var tallies: [Int: QuestionOutcome] = [:]
    var sessionNotes: String = ""
    var activeSessionRecord: TherapySessionRecord?
    var exportedPDFURL: URL?

    // Settings & Accessibility
    var isAIDisabled: Bool = PictureTalkFeatureFlags.isOnDeviceAIDisabled {
        didSet {
            PictureTalkFeatureFlags.isOnDeviceAIDisabled = isAIDisabled
        }
    }
    var hapticsEnabled: Bool = false
    private var usedStemsInSession: [String] = []

    init(
        imageProvider: any ImageProvider = CompositeImageProvider(),
        sceneAnalyzer: SceneAnalyzer = SceneAnalyzer(),
        questionGenerator: QuestionGenerator? = nil,
        sessionStore: SessionStore? = nil
    ) {
        self.imageProvider = imageProvider
        self.sceneAnalyzer = sceneAnalyzer
        self.questionGenerator = questionGenerator ?? QuestionGenerator()
        self.sessionStore = sessionStore ?? SessionStore()
    }

    var currentPhoto: PhotoAsset? {
        guard photos.indices.contains(currentPhotoIndex) else { return nil }
        return photos[currentPhotoIndex]
    }

    var activeQuery: String {
        let trimmed = customQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? selectedTopic.rawValue : trimmed
    }

    var availabilityBanner: String? {
        questionGenerator.availabilityStatus.bannerMessage
    }

    var isProviderConfigured: Bool {
        imageProvider.isConfigured
    }

    // MARK: - Photo Loading

    func searchAndLoadFirstPhoto(resetPage: Bool = true) async {
        if resetPage {
            currentPage = 1
            currentPhotoIndex = 0
        }
        isLoadingPhoto = true
        photoError = nil
        resetSceneAndQuestions()

        do {
            let results = try await imageProvider.searchPhotos(query: activeQuery, page: currentPage, perPage: 10)
            photos = results
            currentPhotoIndex = 0
            await loadCurrentPhotoImageAndAnalyze()
        } catch {
            photoError = error.localizedDescription
            photos = []
            currentImageData = nil
        }

        isLoadingPhoto = false
    }

    func nextPhoto() async {
        guard !photos.isEmpty else {
            await searchAndLoadFirstPhoto()
            return
        }

        if currentPhotoIndex + 1 < photos.count {
            currentPhotoIndex += 1
            resetSceneAndQuestions()
            await loadCurrentPhotoImageAndAnalyze()
        } else {
            currentPage += 1
            await searchAndLoadFirstPhoto(resetPage: false)
        }
    }

    private func loadCurrentPhotoImageAndAnalyze() async {
        guard let photo = currentPhoto else { return }
        isLoadingPhoto = true
        photoError = nil

        do {
            let data = try await imageProvider.loadImageData(from: photo.imageURL)
            currentImageData = data
            await imageProvider.trackDownloadIfNeeded(for: photo)
            await analyzeCurrentPhoto()
        } catch {
            photoError = error.localizedDescription
            currentImageData = nil
        }

        isLoadingPhoto = false
    }

    // MARK: - Stage A + Stage B1: Analyze Scene

    func analyzeCurrentPhoto() async {
        guard let data = currentImageData, let photo = currentPhoto else { return }
        isAnalyzingScene = true
        isSceneConfirmed = false
        questions = []
        tallies = [:]

        do {
            let facts = try await sceneAnalyzer.analyze(imageData: data, photo: photo)
            sceneFacts = facts

            let result = await questionGenerator.analyzeScene(facts: facts) { [weak self] partial in
                self?.sceneUnderstanding = partial
            }
            sceneUnderstanding = result.scene
            usedTemplateFallback = result.usedFallback
        } catch {
            photoError = "Could not analyze photo on-device: \(error.localizedDescription)"
        }

        isAnalyzingScene = false
    }

    // MARK: - Clinician Confirmation & Editing

    func removeKeyObject(at index: Int) {
        guard var scene = sceneUnderstanding, scene.keyObjects.indices.contains(index) else { return }
        scene.keyObjects.remove(at: index)
        sceneUnderstanding = scene
        if isSceneConfirmed {
            Task { await generateQuestions() }
        }
    }

    func addKeyObject() {
        let trimmed = newObjectDraft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, var scene = sceneUnderstanding else { return }
        if !scene.keyObjects.contains(where: { $0.caseInsensitiveCompare(trimmed) == .orderedSame }) {
            scene.keyObjects.append(trimmed)
            sceneUnderstanding = scene
        }
        newObjectDraft = ""
        if isSceneConfirmed {
            Task { await generateQuestions() }
        }
    }

    func confirmSceneAndGenerate() async {
        if sceneUnderstanding == nil, currentImageData != nil {
            await analyzeCurrentPhoto()
        }
        isSceneConfirmed = true
        await generateQuestions()
    }

    // MARK: - Stage B2: Question Generation

    func generateQuestions() async {
        let facts: SceneFacts
        if let existingFacts = sceneFacts {
            facts = existingFacts
        } else {
            facts = SceneFactsMapper.map(
                classificationLabels: [],
                animalLabels: [],
                humanRectangleCount: 0,
                faceCount: 0,
                poseHints: [],
                recognizedText: [],
                dominantColors: [],
                altText: currentPhoto?.altText ?? activeQuery,
                tags: currentPhoto?.tags ?? SceneFacts.tokenize(activeQuery)
            )
            sceneFacts = facts
        }

        let scene: SceneUnderstanding
        if let existingScene = sceneUnderstanding {
            scene = existingScene
        } else {
            scene = TemplateQuestionGenerator.sceneUnderstanding(from: facts)
            sceneUnderstanding = scene
        }

        isSceneConfirmed = true
        isGeneratingQuestions = true
        questions = []
        tallies = [:]

        if selectedMode == .speechSound {
            suggestedSpeechWords = await questionGenerator.suggestSpeechSoundWords(
                targetSound: targetSpeechSound,
                scene: scene,
                facts: facts
            )
        } else {
            suggestedSpeechWords = []
        }

        let result = await questionGenerator.generateQuestions(
            scene: scene,
            facts: facts,
            level: selectedLevel,
            mode: selectedMode,
            languageTarget: languageTarget,
            utteranceLength: utteranceLength,
            targetSound: targetSpeechSound,
            previousStems: usedStemsInSession
        ) { [weak self] partial in
            self?.questions = partial
        }

        questions = result.questions
        usedTemplateFallback = result.usedFallback
        usedStemsInSession.append(contentsOf: result.questions.map { QuestionGroundingValidator.stem(of: $0.text) })
        prepareSessionRecord(scene: scene)
        isGeneratingQuestions = false
    }

    // MARK: - Auto-Suggest Level & Tallies

    func autoSuggestLevel() {
        selectedLevel = sessionStore.suggestedLevel(defaultingTo: selectedLevel)
        if isSceneConfirmed {
            Task { await generateQuestions() }
        }
    }

    func recordTally(index: Int, outcome: QuestionOutcome) {
        tallies[index] = outcome
        persistCurrentSession()
    }

    func saveNotes() {
        persistCurrentSession()
    }

    func prepareExportPDF() {
        persistCurrentSession()
        if let record = activeSessionRecord {
            exportedPDFURL = sessionStore.exportPDF(for: record)
        }
    }

    // MARK: - Speech Synthesis

    func speak(_ text: String) {
        if speechSynthesizer.isSpeaking {
            speechSynthesizer.stopSpeaking(at: .immediate)
        }
        let utterance = AVSpeechUtterance(string: text)
        utterance.rate = selectedMode == .stuttering ? 0.42 : 0.48
        utterance.voice = AVSpeechSynthesisVoice(language: "en-US")
        speechSynthesizer.speak(utterance)
    }

    // MARK: - Helpers

    private func resetSceneAndQuestions() {
        sceneFacts = nil
        sceneUnderstanding = nil
        isSceneConfirmed = false
        questions = []
        tallies = [:]
        suggestedSpeechWords = []
        activeSessionRecord = nil
        exportedPDFURL = nil
    }

    private func prepareSessionRecord(scene: SceneUnderstanding) {
        guard let photo = currentPhoto else { return }
        let record = TherapySessionRecord(
            topic: activeQuery,
            modeRaw: selectedMode.rawValue,
            level: selectedLevel.rawValue,
            photoID: photo.id,
            photographer: photo.photographer,
            sceneSummary: scene.summary,
            notes: sessionNotes
        )
        activeSessionRecord = record
        sessionStore.saveSession(record)
    }

    private func persistCurrentSession() {
        guard let record = activeSessionRecord else { return }
        record.notes = sessionNotes
        record.entries = tallies.sorted { $0.key < $1.key }.compactMap { idx, outcome in
            guard questions.indices.contains(idx) else { return nil }
            let q = questions[idx]
            return QuestionTallyRecord(
                level: q.level,
                questionText: q.text,
                targetFocus: q.targetFocus,
                outcomeRaw: outcome.rawValue
            )
        }
        sessionStore.saveSession(record)
        exportedPDFURL = sessionStore.exportPDF(for: record)
    }
}
