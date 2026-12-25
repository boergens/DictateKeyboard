package dev.patrickgold.florisboard.ime.nlp.recording

import java.io.File
import java.io.IOException
import java.nio.file.Files
import java.security.KeyPairGenerator
import java.security.spec.MGF1ParameterSpec
import javax.crypto.AEADBadTagException
import javax.crypto.Cipher
import javax.crypto.spec.GCMParameterSpec
import javax.crypto.spec.OAEPParameterSpec
import javax.crypto.spec.PSource
import javax.crypto.spec.SecretKeySpec
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNull
import okhttp3.OkHttpClient
import okhttp3.Protocol
import okhttp3.Request
import okhttp3.Response
import okhttp3.ResponseBody.Companion.toResponseBody
import okio.Buffer

class SituationReportTest {
    private val keys = KeyPairGenerator.getInstance("RSA").apply { initialize(2048) }.generateKeyPair()

    private fun open(sealed: ByteArray): ByteArray {
        val end = 3 + (sealed[1].toInt() and 255) * 256 + (sealed[2].toInt() and 255)
        val outer = Cipher.getInstance("RSA/ECB/OAEPWithSHA-256AndMGF1Padding")
        outer.init(Cipher.DECRYPT_MODE, keys.private, OAEPParameterSpec("SHA-256", "MGF1", MGF1ParameterSpec.SHA256, PSource.PSpecified.DEFAULT))
        val key = SecretKeySpec(outer.doFinal(sealed.copyOfRange(3, end)), "AES")
        val inner = Cipher.getInstance("AES/GCM/NoPadding").apply { init(Cipher.DECRYPT_MODE, key, GCMParameterSpec(128, sealed, end, 12)) }
        return inner.doFinal(sealed, end + 12, sealed.size - end - 12)
    }

    @Test
    fun `what is sealed can be opened with the key, and nothing of it shows without`() {
        val text = "once upon a time ".repeat(5_000).toByteArray()
        val sealed = Sealed.seal(text, keys.public.encoded)
        assertContentEquals(text, open(sealed))
        assertFalse("once upon" in sealed.toString(Charsets.ISO_8859_1))
        assertFalse(sealed.contentEquals(Sealed.seal(text, keys.public.encoded)))
        assertFailsWith<AEADBadTagException> { open(sealed.copyOf().also { it[it.size - 20]++ }) }
    }

    @Test
    fun `a report has arrived only if the mailbox says so`() {
        val file = File(Files.createTempDirectory("report").toFile(), "1798200000000.bin").apply { writeText("sealed") }
        val requests = ArrayList<Request>()
        /** One whose requests go nowhere and are answered with [code]. */
        fun answering(code: Int) = OkHttpClient.Builder().addInterceptor { chain ->
            requests += chain.request()
            Response.Builder().request(chain.request()).protocol(Protocol.HTTP_1_1).code(code).message("").body("".toResponseBody()).build()
        }.build()
        val url = "https://mailbox.invalid/reports"
        assertNull(SituationReport.put(answering(201), url, "abc", file))
        val request = requests.single()
        assertEquals(listOf("PUT", "$url/1798200000000.bin", "Bearer abc", "sealed"), listOf(request.method, request.url.toString(), request.header("Authorization"), Buffer().also { request.body!!.writeTo(it) }.readUtf8()))
        assertEquals("the mailbox says 401", SituationReport.put(answering(401), url, "abc", file))
        val offline = OkHttpClient.Builder().addInterceptor { throw IOException("no connection") }.build()
        assertEquals("no connection", SituationReport.put(offline, url, "abc", file))
        file.parentFile!!.deleteRecursively()
    }

    /** Whoever builds the app without a mailbox of their own, all public releases included, has none of this. */
    @Test
    fun `without a mailbox the code word is a word`() = assertFalse(SituationReport.isOn)
}
