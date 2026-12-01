//
//  CloudBarista.swift
//  modelsession
//
//  A cloud fallback so the barista still works where on-device Apple
//  Intelligence can't run (e.g., the simulator). Speaks to any
//  OpenAI-compatible /chat/completions endpoint: OpenAI, OpenRouter,
//  Ollama (http://localhost:11434/v1), LM Studio, vLLM, …
//

import Foundation

struct CloudBarista: Sendable {
    struct Config: Codable, Equatable, Sendable {
        var apiKey: String
        var baseURL: String
        var model: String
    }

    static let defaultConfig = Config(
        apiKey: "",
        baseURL: "https://api.openai.com/v1",
        model: "gpt-4o-mini"
    )

    private static let storageKey = "cloudBaristaConfig"

    /// The last saved config (the defaults until one is saved).
    static var saved: Config {
        guard
            let data = UserDefaults.standard.data(forKey: storageKey),
            let config = try? JSONDecoder().decode(Config.self, from: data)
        else { return CloudBarista.defaultConfig }
        return config
    }

    static func save(_ config: Config) {
        guard let data = try? JSONEncoder().encode(config) else { return }
        UserDefaults.standard.set(data, forKey: storageKey)
    }

    let config: Config

    /// True when a key is present or a local server endpoint is configured.
    var isEnabled: Bool {
        if !config.apiKey.trimmingCharacters(in: .whitespaces).isEmpty {
            return true
        }
        let lowerURL = config.baseURL.lowercased()
        return lowerURL.contains("localhost") || lowerURL.contains("127.0.0.1")
    }

    enum CloudBaristaError: LocalizedError, Sendable {
        case invalidEndpoint
        case http(Int, String)
        case badResponse

        var errorDescription: String? {
            switch self {
            case .invalidEndpoint:
                return "The cloud endpoint URL isn't valid — check the base URL in Settings."
            case .http(let code, let body):
                return "Cloud API error \(code): \(String(body.prefix(200)))"
            case .badResponse:
                return "The cloud API returned an unexpected response."
            }
        }
    }

    /// Asks the configured cloud model for the barista's next line.
    /// `history` is the recent conversation, oldest first, with roles
    /// already mapped to "user" / "assistant".
    func reply(
        to history: [(role: String, text: String)],
        instructions: String
    ) async throws -> String {
        var base = config.baseURL.trimmingCharacters(in: .whitespacesAndNewlines)
        while base.hasSuffix("/") { base.removeLast() }
        guard !base.isEmpty, let url = URL(string: base + "/chat/completions") else {
            throw CloudBaristaError.invalidEndpoint
        }

        var request = URLRequest(url: url, timeoutInterval: 30)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        if !config.apiKey.isEmpty {
            request.setValue("Bearer \(config.apiKey)", forHTTPHeaderField: "Authorization")
        }

        var messages: [[String: String]] = [["role": "system", "content": instructions]]
        messages += history.map { ["role": $0.role, "content": $0.text] }
        let payload: [String: Any] = [
            "model": config.model,
            "messages": messages,
            "max_tokens": 120,
            "temperature": 0.8
        ]
        request.httpBody = try JSONSerialization.data(withJSONObject: payload)

        let (data, response) = try await URLSession.shared.data(for: request)
        guard let http = response as? HTTPURLResponse else {
            throw CloudBaristaError.badResponse
        }
        guard (200..<300).contains(http.statusCode) else {
            throw CloudBaristaError.http(http.statusCode, String(data: data, encoding: .utf8) ?? "")
        }

        guard
            let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
            let choices = json["choices"] as? [[String: Any]],
            let message = choices.first?["message"] as? [String: Any],
            let content = message["content"] as? String
        else {
            throw CloudBaristaError.badResponse
        }
        return content.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
