//
//  PictureTalkTests.swift
//  modelsessionTests
//
//  Created by user@89 on 19/11/26.
//

import Testing
@testable import modelsession

@MainActor
struct PictureTalkTests {

    @Test func visionToSceneFactsMappingFiltersLowConfidenceAndInfersSetting() {
        let facts = SceneFactsMapper.map(
            classificationLabels: [
                LabeledConfidence(label: "kite", confidence: 0.92),
                LabeledConfidence(label: "outdoor_park", confidence: 0.65),
                LabeledConfidence(label: "noise_label", confidence: 0.12)
            ],
            animalLabels: [
                LabeledConfidence(label: "dog", confidence: 0.88),
                LabeledConfidence(label: "cat", confidence: 0.10)
            ],
            humanRectangleCount: 1,
            faceCount: 2,
            poseHints: ["reaching", "standing", "reaching"],
            recognizedText: ["PARK"],
            dominantColors: ["blue", "green"],
            altText: "Child flying a kite in the park",
            tags: ["kite", "park"]
        )

        #expect(facts.objects.map(\.label) == ["kite", "outdoor park"])
        #expect(facts.animals.map(\.label) == ["dog"])
        #expect(facts.peopleCount == 2)
        #expect(facts.poseHints == ["reaching", "standing"])
        #expect(facts.settingGuess == "park")
    }

    @Test func templateFallbackProducesFiveGradedQuestionsPerLevel() {
        let facts = SceneFacts(
            objects: [LabeledConfidence(label: "kite", confidence: 0.9), LabeledConfidence(label: "sky", confidence: 0.8)],
            peopleCount: 1,
            animals: [],
            dominantColors: ["blue"],
            settingGuess: "park",
            poseHints: ["reaching"],
            recognizedText: [],
            altText: "Child flying a blue kite",
            tags: ["kite"]
        )
        let scene = TemplateQuestionGenerator.sceneUnderstanding(from: facts)
        #expect(!scene.summary.isEmpty)
        #expect(!scene.keyObjects.isEmpty)

        for level in QuestionLevel.allCases {
            let questions = TemplateQuestionGenerator.generateQuestions(
                scene: scene,
                facts: facts,
                level: level,
                mode: .language,
                languageTarget: .verbs,
                utteranceLength: .sentence,
                targetSound: "s"
            )
            #expect(questions.count == 5)
            #expect(questions.allSatisfy { $0.level == level.rawValue })

            let stems = Set(questions.map { QuestionGroundingValidator.stem(of: $0.text) })
            #expect(stems.count == 5)
        }
    }

    @Test func groundingValidatorAcceptsSceneFactsAndRejectsInventedDistractors() {
        let facts = SceneFacts(
            objects: [LabeledConfidence(label: "kite", confidence: 0.9), LabeledConfidence(label: "grass", confidence: 0.7)],
            peopleCount: 1,
            animals: [LabeledConfidence(label: "dog", confidence: 0.85)],
            dominantColors: ["blue", "green"],
            settingGuess: "park",
            poseHints: ["running"],
            recognizedText: [],
            altText: "Child running with a kite and a dog",
            tags: ["kite"]
        )

        #expect(QuestionGroundingValidator.isGrounded("Can you find the kite?", in: facts))
        #expect(QuestionGroundingValidator.isGrounded("What is the dog doing on the grass?", in: facts))
        #expect(!QuestionGroundingValidator.isGrounded("Why is the elephant riding an ambulance?", in: facts))
    }

    @Test func safetyFilterBlocksUnsafeQueries() {
        #expect(PhotoSafetyFilter.isSafeQuery("child flying a kite"))
        #expect(!PhotoSafetyFilter.isSafeQuery("hospital injury scene"))
        #expect(!PhotoSafetyFilter.isSafeQuery("violent fight"))
    }
}
