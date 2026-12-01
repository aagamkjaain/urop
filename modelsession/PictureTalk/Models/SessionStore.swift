//
//  SessionStore.swift
//  modelsession
//
//  Created by user@89 on 19/11/26.
//

import Foundation
import SwiftData
import UIKit

@Model
final class TherapySessionRecord {
    @Attribute(.unique) var id: UUID
    var date: Date
    var topic: String
    var modeRaw: String
    var level: Int
    var photoID: String
    var photographer: String
    var sceneSummary: String
    var notes: String

    @Relationship(deleteRule: .cascade, inverse: \QuestionTallyRecord.session)
    var entries: [QuestionTallyRecord]

    init(
        id: UUID = UUID(),
        date: Date = .now,
        topic: String,
        modeRaw: String,
        level: Int,
        photoID: String,
        photographer: String,
        sceneSummary: String,
        notes: String = "",
        entries: [QuestionTallyRecord] = []
    ) {
        self.id = id
        self.date = date
        self.topic = topic
        self.modeRaw = modeRaw
        self.level = level
        self.photoID = photoID
        self.photographer = photographer
        self.sceneSummary = sceneSummary
        self.notes = notes
        self.entries = entries
    }
}

@Model
final class QuestionTallyRecord {
    @Attribute(.unique) var id: UUID
    var level: Int
    var questionText: String
    var targetFocus: String
    var outcomeRaw: String
    var timestamp: Date
    var session: TherapySessionRecord?

    init(
        id: UUID = UUID(),
        level: Int,
        questionText: String,
        targetFocus: String,
        outcomeRaw: String,
        timestamp: Date = .now
    ) {
        self.id = id
        self.level = level
        self.questionText = questionText
        self.targetFocus = targetFocus
        self.outcomeRaw = outcomeRaw
        self.timestamp = timestamp
    }
}

@MainActor
final class SessionStore {
    let container: ModelContainer

    init(inMemory: Bool = false) {
        let schema = Schema([TherapySessionRecord.self, QuestionTallyRecord.self])
        let config = ModelConfiguration(schema: schema, isStoredInMemoryOnly: inMemory)
        do {
            self.container = try ModelContainer(for: schema, configurations: [config])
        } catch {
            fatalError("Failed to initialize SwiftData ModelContainer: \(error)")
        }
    }

    var context: ModelContext {
        container.mainContext
    }

    func fetchRecentSessions(limit: Int = 20) -> [TherapySessionRecord] {
        var descriptor = FetchDescriptor<TherapySessionRecord>(
            sortBy: [SortDescriptor(\.date, order: .reverse)]
        )
        descriptor.fetchLimit = limit
        return (try? context.fetch(descriptor)) ?? []
    }

    func saveSession(_ record: TherapySessionRecord) {
        if record.modelContext == nil {
            context.insert(record)
        }
        try? context.save()
    }

    /// Suggests the next question level (1...4) from the most recent session's tally performance.
    /// - >= 80% Correct: step up one level (max 4)
    /// - < 50% Correct (with Not Yet items): step down one level (min 1)
    /// - Otherwise: keep the last practiced level
    func suggestedLevel(defaultingTo fallback: QuestionLevel = .level1) -> QuestionLevel {
        let recent = fetchRecentSessions(limit: 5)
        guard let latest = recent.first(where: { !$0.entries.isEmpty }) else {
            return fallback
        }

        let total = Double(latest.entries.count)
        let correctCount = Double(latest.entries.filter { $0.outcomeRaw == QuestionOutcome.correct.rawValue }.count)
        let ratio = correctCount / max(1, total)

        let rawSuggested: Int
        if ratio >= 0.8 {
            rawSuggested = min(4, latest.level + 1)
        } else if ratio < 0.5 {
            rawSuggested = max(1, latest.level - 1)
        } else {
            rawSuggested = latest.level
        }

        return QuestionLevel(rawValue: rawSuggested) ?? fallback
    }

    /// Renders a clinician-friendly PDF summary of a therapy session for ShareLink / share sheet export.
    func exportPDF(for record: TherapySessionRecord) -> URL? {
        let pageRect = CGRect(x: 0, y: 0, width: 612, height: 792)
        let renderer = UIGraphicsPDFRenderer(bounds: pageRect)

        let data = renderer.pdfData { ctx in
            ctx.beginPage()
            var y: CGFloat = 44
            let left: CGFloat = 40
            let contentWidth: CGFloat = pageRect.width - 80

            func drawText(_ text: String, font: UIFont, color: UIColor = .label, spacing: CGFloat = 8) {
                let attrs: [NSAttributedString.Key: Any] = [.font: font, .foregroundColor: color]
                let bounding = (text as NSString).boundingRect(
                    with: CGSize(width: contentWidth, height: .greatestFiniteMagnitude),
                    options: [.usesLineFragmentOrigin, .usesFontLeading],
                    attributes: attrs,
                    context: nil
                )
                if y + bounding.height > pageRect.height - 44 {
                    ctx.beginPage()
                    y = 44
                }
                (text as NSString).draw(in: CGRect(x: left, y: y, width: contentWidth, height: bounding.height + 2), withAttributes: attrs)
                y += bounding.height + spacing
            }

            drawText("PictureTalk Therapy Session Summary", font: .boldSystemFont(ofSize: 20), spacing: 6)
            let formattedDate = record.date.formatted(date: .abbreviated, time: .shortened)
            drawText("Date: \(formattedDate)   |   Topic: \(record.topic)", font: .systemFont(ofSize: 12), color: .secondaryLabel, spacing: 4)
            drawText("Mode: \(record.modeRaw)   |   Level: \(record.level)   |   Photo by: \(record.photographer)", font: .systemFont(ofSize: 12), color: .secondaryLabel, spacing: 14)

            if !record.sceneSummary.isEmpty {
                drawText("Scene Summary", font: .boldSystemFont(ofSize: 14), spacing: 4)
                drawText(record.sceneSummary, font: .systemFont(ofSize: 12), spacing: 14)
            }

            drawText("Question Tallies (\(record.entries.count))", font: .boldSystemFont(ofSize: 14), spacing: 6)
            for (idx, entry) in record.entries.enumerated() {
                drawText("\(idx + 1). [\(entry.outcomeRaw)] \(entry.questionText)", font: .systemFont(ofSize: 12), spacing: 2)
                drawText("   Focus: \(entry.targetFocus) (Level \(entry.level))", font: .systemFont(ofSize: 10), color: .secondaryLabel, spacing: 8)
            }

            if !record.notes.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                y += 6
                drawText("Clinician Notes", font: .boldSystemFont(ofSize: 14), spacing: 4)
                drawText(record.notes, font: .systemFont(ofSize: 12), spacing: 8)
            }
        }

        let filename = "PictureTalk-Session-\(record.id.uuidString.prefix(8)).pdf"
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(filename)
        do {
            try data.write(to: url, options: .atomic)
            return url
        } catch {
            return nil
        }
    }
}
