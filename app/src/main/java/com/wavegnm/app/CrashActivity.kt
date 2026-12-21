package com.wavegnm.app

import android.app.Activity
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.graphics.Color
import android.os.Build
import android.os.Bundle
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast

class CrashActivity : Activity() {

    companion object {
        const val EXTRA_TRACE = "extra_trace"
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val trace = intent.getStringExtra(EXTRA_TRACE) ?: "Unknown error"
        val deviceInfo = "Device: ${Build.MANUFACTURER} ${Build.MODEL} (Android ${Build.VERSION.RELEASE}, SDK ${Build.VERSION.SDK_INT})"
        val fullReport = "$deviceInfo\n\n$trace"

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.parseColor("#0B1020"))
            setPadding(32, 64, 32, 32)
        }

        val title = TextView(this).apply {
            text = "WaveGNM Diagnostic Report"
            textSize = 18f
            setTextColor(Color.parseColor("#4CC9F0"))
            setPadding(0, 0, 0, 16)
        }

        val copyBtn = Button(this).apply {
            text = "Copy Error Report"
            setOnClickListener {
                val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                cm.setPrimaryClip(ClipData.newPlainText("WaveGNM Crash", fullReport))
                Toast.makeText(this@CrashActivity, "Copied to clipboard", Toast.LENGTH_SHORT).show()
            }
        }

        val scroll = ScrollView(this)
        val body = TextView(this).apply {
            text = fullReport
            textSize = 12f
            setTextColor(Color.parseColor("#F1F5F9"))
            setPadding(0, 16, 0, 16)
        }
        scroll.addView(body)

        root.addView(title)
        root.addView(copyBtn)
        root.addView(scroll)
        setContentView(root)
    }
}
