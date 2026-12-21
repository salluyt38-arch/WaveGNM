package com.wavegnm.app

import android.content.Context
import android.content.SharedPreferences

/**
 * WaveGuard-compatible BYOK (Bring Your Own Key) Multi-Provider AI Configuration.
 * Requires a valid API key from any supported or custom provider before 3D AI tracking/generation runs.
 */
class VisionConfig(context: Context) {

    enum class Provider(
        val id: String,
        val label: String,
        val defaultUrl: String,
        val defaultModel: String
    ) {
        AUTO("auto", "Auto-Detect (Paste API Key)", "", ""),
        GEMINI("gemini", "Google Gemini", "https://generativelanguage.googleapis.com/v1beta", "gemini-2.5-flash"),
        OPENAI("openai", "OpenAI", "https://api.openai.com/v1", "gpt-4o-mini"),
        OPENROUTER("openrouter", "OpenRouter", "https://openrouter.ai/api/v1", "google/gemini-2.0-flash-exp:free"),
        GROQ("groq", "Groq", "https://api.groq.com/openai/v1", "meta-llama/llama-4-scout-17b-16e-instruct"),
        GROK("grok", "xAI Grok", "https://api.x.ai/v1", "grok-2-vision-1212"),
        DEEPSEEK("deepseek", "DeepSeek", "https://api.deepseek.com/v1", "deepseek-chat"),
        HUGGINGFACE("huggingface", "Hugging Face (hf_...)", "https://router.huggingface.co/v1", "Qwen/Qwen2.5-VL-7B-Instruct"),
        ANTHROPIC("anthropic", "Anthropic Claude", "https://api.anthropic.com/v1", "claude-sonnet-4-5"),
        CUSTOM("custom", "Custom OpenAI-Compatible URL", "", "")
    }

    data class Settings(
        val provider: Provider,
        val apiKey: String,
        val baseUrl: String,
        val model: String
    ) {
        val effectiveProvider: Provider
            get() = if (provider == Provider.AUTO) detectProvider(apiKey) else provider
    }

    private val prefs: SharedPreferences =
        context.getSharedPreferences("wavegnm_vision", Context.MODE_PRIVATE)

    val configured: Boolean
        get() = !prefs.getString("apiKey", "").isNullOrBlank()

    fun save(provider: Provider, apiKey: String, baseUrl: String, model: String) {
        val cleanKey = apiKey.trim()
            .removePrefix("Bearer ")
            .removePrefix("bearer ")
            .replace(Regex("\\s+"), "")
        val resolved = if (provider == Provider.AUTO) detectProvider(cleanKey) else provider
        prefs.edit()
            .putString("provider", provider.id)
            .putString("apiKey", cleanKey)
            .putString("baseUrl", baseUrl.trim().ifEmpty { resolved.defaultUrl }.trimEnd('/'))
            .putString("model", model.trim().ifEmpty { resolved.defaultModel })
            .apply()
    }

    fun load(): Settings? {
        if (!configured) return null
        val saved = Provider.entries.firstOrNull { it.id == prefs.getString("provider", null) }
            ?: Provider.AUTO
        val key = prefs.getString("apiKey", "").orEmpty()
        val effective = if (saved == Provider.AUTO) detectProvider(key) else saved
        return Settings(
            provider = saved,
            apiKey = key,
            baseUrl = prefs.getString("baseUrl", "").orEmpty().ifBlank { effective.defaultUrl },
            model = prefs.getString("model", "").orEmpty().ifBlank { effective.defaultModel }
        )
    }

    fun clear() {
        prefs.edit().clear().apply()
    }

    companion object {
        fun detectProvider(apiKey: String): Provider {
            val k = apiKey.trim()
            return when {
                k.startsWith("AIza") -> Provider.GEMINI
                k.startsWith("hf_") -> Provider.HUGGINGFACE
                k.startsWith("xai-") -> Provider.GROK
                k.startsWith("sk-or-") -> Provider.OPENROUTER
                k.startsWith("gsk_") -> Provider.GROQ
                k.startsWith("sk-ant-") -> Provider.ANTHROPIC
                k.startsWith("sk-proj-") || k.startsWith("sk-svcacct-") -> Provider.OPENAI
                k.startsWith("sk-") && k.length >= 20 &&
                    k.substring(3).all { it in '0'..'9' || it in 'a'..'f' } -> Provider.DEEPSEEK
                k.startsWith("sk-") -> Provider.OPENAI
                else -> Provider.GEMINI
            }
        }
    }
}
