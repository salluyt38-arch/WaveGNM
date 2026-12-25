package com.wavegnm.app.gl

import android.content.Context
import android.graphics.PixelFormat
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import android.util.Log
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import com.wavegnm.app.model.GnmHeadState
import com.wavegnm.app.model.RenderMode
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.ShortBuffer
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

class GnmGlRenderer(
    private val meshGenerator: GnmHeadMeshGenerator
) : GLSurfaceView.Renderer {

    companion object {
        private const val TAG = "GnmGlRenderer"
    }

    @Volatile
    var targetState: GnmHeadState = GnmHeadState()

    @Volatile
    var orbitYaw: Float = 0f

    @Volatile
    var orbitPitch: Float = 5f

    @Volatile
    var cameraDistance: Float = 2.65f

    @Volatile
    var isTransparentOverlay: Boolean = false

    private var program = 0
    private val projMatrix = FloatArray(16)
    private val viewMatrix = FloatArray(16)
    private val modelMatrix = FloatArray(16)
    private val mvpMatrix = FloatArray(16)

    private var posBuffer: FloatBuffer? = null
    private var normBuffer: FloatBuffer? = null
    private var colBuffer: FloatBuffer? = null
    private var idxBuffer: ShortBuffer? = null
    private var wireIdxBuffer: ShortBuffer? = null
    private var indexCount: Int = 0
    private var wireIndexCount: Int = 0
    private var lastRenderedState: GnmHeadState? = null
    private var lastWasRealMesh: Boolean = false

    private val vertexShaderCode = """
        uniform mat4 uMVPMatrix;
        uniform mat4 uModelMatrix;
        attribute vec3 aPosition;
        attribute vec3 aNormal;
        attribute vec3 aColor;
        varying vec3 vNormal;
        varying vec3 vColor;
        void main() {
            vNormal = normalize((uModelMatrix * vec4(aNormal, 0.0)).xyz);
            vColor = aColor;
            gl_Position = uMVPMatrix * vec4(aPosition, 1.0);
        }
    """.trimIndent()

    private val fragmentShaderCode = """
        precision mediump float;
        varying vec3 vNormal;
        varying vec3 vColor;
        uniform float uWireframe;
        void main() {
            if (uWireframe > 0.5) {
                gl_FragColor = vec4(0.30, 0.85, 0.98, 1.0);
                return;
            }
            vec3 lightDir = normalize(vec3(0.2, 0.5, 1.0));
            vec3 rimDir = normalize(vec3(-0.6, 0.2, -0.5));
            float diff = max(dot(vNormal, lightDir), 0.0);
            float rim = max(dot(vNormal, rimDir), 0.0) * 0.18;
            vec3 lit = vColor * (0.45 + 0.55 * diff) + vec3(0.22, 0.40, 0.60) * rim;
            gl_FragColor = vec4(lit, 1.0);
        }
    """.trimIndent()

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES20.glClearColor(0.043f, 0.063f, 0.125f, 1.0f)
        GLES20.glEnable(GLES20.GL_DEPTH_TEST)
        GLES20.glEnable(GLES20.GL_CULL_FACE)
        GLES20.glCullFace(GLES20.GL_BACK)
        lastRenderedState = null
        posBuffer = null

        val vShader = loadShader(GLES20.GL_VERTEX_SHADER, vertexShaderCode)
        val fShader = loadShader(GLES20.GL_FRAGMENT_SHADER, fragmentShaderCode)
        program = GLES20.glCreateProgram().also {
            GLES20.glAttachShader(it, vShader)
            GLES20.glAttachShader(it, fShader)
            GLES20.glLinkProgram(it)
            val linkStatus = IntArray(1)
            GLES20.glGetProgramiv(it, GLES20.GL_LINK_STATUS, linkStatus, 0)
            if (linkStatus[0] == 0) {
                Log.e(TAG, "Program link failed: ${GLES20.glGetProgramInfoLog(it)}")
                GLES20.glDeleteProgram(it)
            }
        }
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        GLES20.glViewport(0, 0, width, height)
        val ratio = width.toFloat() / height.coerceAtLeast(1).toFloat()
        Matrix.perspectiveM(projMatrix, 0, 40f, ratio, 0.1f, 20f)
    }

    override fun onDrawFrame(gl: GL10?) {
        try {
            if (isTransparentOverlay) {
                GLES20.glClearColor(0f, 0f, 0f, 0f)
            } else {
                GLES20.glClearColor(0.043f, 0.063f, 0.125f, 1.0f)
            }
            GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)
            if (program == 0) return

            val state = targetState
            val isReal = meshGenerator.isRealGnmMesh
            if (state != lastRenderedState || isReal != lastWasRealMesh || posBuffer == null) {
                val mesh = meshGenerator.generate(state)
                uploadBuffers(mesh)
                lastRenderedState = state
                lastWasRealMesh = isReal
            }

        Matrix.setLookAtM(viewMatrix, 0, 0f, 0f, cameraDistance, 0f, -0.05f, 0f, 0f, 1f, 0f)
        Matrix.setIdentityM(modelMatrix, 0)
        Matrix.rotateM(modelMatrix, 0, orbitPitch + state.pose.pitchDeg, 1f, 0f, 0f)
        Matrix.rotateM(modelMatrix, 0, orbitYaw + state.pose.yawDeg, 0f, 1f, 0f)
        Matrix.rotateM(modelMatrix, 0, state.pose.rollDeg, 0f, 0f, 1f)

        val pv = FloatArray(16)
        Matrix.multiplyMM(pv, 0, projMatrix, 0, viewMatrix, 0)
        Matrix.multiplyMM(mvpMatrix, 0, pv, 0, modelMatrix, 0)

        GLES20.glUseProgram(program)
        val posHandle = GLES20.glGetAttribLocation(program, "aPosition")
        val normHandle = GLES20.glGetAttribLocation(program, "aNormal")
        val colHandle = GLES20.glGetAttribLocation(program, "aColor")
        val mvpHandle = GLES20.glGetUniformLocation(program, "uMVPMatrix")
        val modelHandle = GLES20.glGetUniformLocation(program, "uModelMatrix")
        val wireHandle = GLES20.glGetUniformLocation(program, "uWireframe")

        GLES20.glUniformMatrix4fv(mvpHandle, 1, false, mvpMatrix, 0)
        GLES20.glUniformMatrix4fv(modelHandle, 1, false, modelMatrix, 0)
        val isWire = state.renderMode == RenderMode.WIREFRAME
        GLES20.glUniform1f(wireHandle, if (isWire) 1f else 0f)

        GLES20.glEnableVertexAttribArray(posHandle)
        GLES20.glVertexAttribPointer(posHandle, 3, GLES20.GL_FLOAT, false, 0, posBuffer)

        GLES20.glEnableVertexAttribArray(normHandle)
        GLES20.glVertexAttribPointer(normHandle, 3, GLES20.GL_FLOAT, false, 0, normBuffer)

        GLES20.glEnableVertexAttribArray(colHandle)
        GLES20.glVertexAttribPointer(colHandle, 3, GLES20.GL_FLOAT, false, 0, colBuffer)

        if (isWire) {
            GLES20.glDrawElements(
                GLES20.GL_LINES,
                wireIndexCount,
                GLES20.GL_UNSIGNED_SHORT,
                wireIdxBuffer
            )
        } else {
            GLES20.glDrawElements(
                GLES20.GL_TRIANGLES,
                indexCount,
                GLES20.GL_UNSIGNED_SHORT,
                idxBuffer
            )
        }

        GLES20.glDisableVertexAttribArray(posHandle)
        GLES20.glDisableVertexAttribArray(normHandle)
        GLES20.glDisableVertexAttribArray(colHandle)
        } catch (t: Throwable) {
            Log.e(TAG, "GL draw error", t)
        }
    }

    private fun uploadBuffers(mesh: GnmHeadMeshGenerator.MeshBuffers) {
        if (posBuffer == null || posBuffer!!.capacity() != mesh.positions.size) {
            posBuffer = allocFloat(mesh.positions.size)
            normBuffer = allocFloat(mesh.normals.size)
            colBuffer = allocFloat(mesh.colors.size)
            idxBuffer = ByteBuffer.allocateDirect(mesh.indices.size * 2)
                .order(ByteOrder.nativeOrder()).asShortBuffer()
            wireIdxBuffer = ByteBuffer.allocateDirect(mesh.wireIndices.size * 2)
                .order(ByteOrder.nativeOrder()).asShortBuffer()
            indexCount = mesh.indices.size
            wireIndexCount = mesh.wireIndices.size
        }
        posBuffer!!.clear(); posBuffer!!.put(mesh.positions).position(0)
        normBuffer!!.clear(); normBuffer!!.put(mesh.normals).position(0)
        colBuffer!!.clear(); colBuffer!!.put(mesh.colors).position(0)
        idxBuffer!!.clear(); idxBuffer!!.put(mesh.indices).position(0)
        wireIdxBuffer!!.clear(); wireIdxBuffer!!.put(mesh.wireIndices).position(0)
    }

    private fun allocFloat(size: Int): FloatBuffer =
        ByteBuffer.allocateDirect(size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()

    private fun loadShader(type: Int, code: String): Int =
        GLES20.glCreateShader(type).also { shader ->
            GLES20.glShaderSource(shader, code)
            GLES20.glCompileShader(shader)
            val compiled = IntArray(1)
            GLES20.glGetShaderiv(shader, GLES20.GL_COMPILE_STATUS, compiled, 0)
            if (compiled[0] == 0) {
                Log.e(TAG, "Shader compile failed: ${GLES20.glGetShaderInfoLog(shader)}")
                GLES20.glDeleteShader(shader)
            }
        }
}

class GnmGlSurfaceView(
    context: Context,
    val renderer: GnmGlRenderer
) : GLSurfaceView(context) {
    private var prevX = 0f
    private var prevY = 0f
    private var activePointerId = MotionEvent.INVALID_POINTER_ID

    private val scaleDetector = ScaleGestureDetector(
        context,
        object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
            override fun onScale(detector: ScaleGestureDetector): Boolean {
                renderer.cameraDistance = (renderer.cameraDistance / detector.scaleFactor).coerceIn(1.4f, 4.5f)
                return true
            }
        }
    )

    init {
        setEGLContextClientVersion(2)
        try {
            setEGLConfigChooser(8, 8, 8, 8, 16, 0)
            holder.setFormat(PixelFormat.TRANSLUCENT)
        } catch (_: Throwable) {
            setEGLConfigChooser(true)
        }
        setRenderer(renderer)
        renderMode = RENDERMODE_CONTINUOUSLY
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        scaleDetector.onTouchEvent(event)
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                prevX = event.x
                prevY = event.y
                activePointerId = event.getPointerId(0)
            }
            MotionEvent.ACTION_MOVE -> {
                if (!scaleDetector.isInProgress && activePointerId != MotionEvent.INVALID_POINTER_ID) {
                    val idx = event.findPointerIndex(activePointerId)
                    if (idx >= 0) {
                        val x = event.getX(idx)
                        val y = event.getY(idx)
                        renderer.orbitYaw += (x - prevX) * 0.35f
                        renderer.orbitPitch = (renderer.orbitPitch + (y - prevY) * 0.35f).coerceIn(-60f, 60f)
                        prevX = x
                        prevY = y
                    }
                }
            }
            MotionEvent.ACTION_POINTER_UP -> {
                val pointerIndex = event.actionIndex
                val pointerId = event.getPointerId(pointerIndex)
                if (pointerId == activePointerId) {
                    val newIndex = if (pointerIndex == 0) 1 else 0
                    prevX = event.getX(newIndex)
                    prevY = event.getY(newIndex)
                    activePointerId = event.getPointerId(newIndex)
                }
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                activePointerId = MotionEvent.INVALID_POINTER_ID
            }
        }
        return true
    }
}
