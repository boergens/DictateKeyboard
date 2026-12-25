package dev.patrickgold.florisboard.ime.nlp.recording

import java.security.KeyFactory
import java.security.SecureRandom
import java.security.spec.MGF1ParameterSpec
import java.security.spec.X509EncodedKeySpec
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.spec.GCMParameterSpec
import javax.crypto.spec.OAEPParameterSpec
import javax.crypto.spec.PSource

/**
 * Closes something so that only whoever has the private key can open it, not even the one who closed it: 1, the
 * length of the sealed key in two bytes, that key (AES-256, sealed by RSA-OAEP with SHA-256), 12 bytes of nonce,
 * and the rest (AES-GCM).
 */
internal object Sealed {
    /** [key] is an RSA key as X.509 has it. */
    fun seal(data: ByteArray, key: ByteArray): ByteArray {
        val inner = KeyGenerator.getInstance("AES").apply { init(256) }.generateKey()
        val outer = Cipher.getInstance("RSA/ECB/OAEPWithSHA-256AndMGF1Padding")
        // Said in full, as by its name alone Java takes another function for the mask than everybody else.
        val padding = OAEPParameterSpec("SHA-256", "MGF1", MGF1ParameterSpec.SHA256, PSource.PSpecified.DEFAULT)
        outer.init(Cipher.ENCRYPT_MODE, KeyFactory.getInstance("RSA").generatePublic(X509EncodedKeySpec(key)), padding)
        val sealedKey = outer.doFinal(inner.encoded)
        val nonce = ByteArray(12).also { SecureRandom().nextBytes(it) }
        val body = Cipher.getInstance("AES/GCM/NoPadding").apply { init(Cipher.ENCRYPT_MODE, inner, GCMParameterSpec(128, nonce)) }.doFinal(data)
        return byteArrayOf(1, (sealedKey.size shr 8).toByte(), sealedKey.size.toByte()) + sealedKey + nonce + body
    }
}
