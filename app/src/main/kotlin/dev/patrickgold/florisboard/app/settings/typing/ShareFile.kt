package dev.patrickgold.florisboard.app.settings.typing

import android.content.Context
import android.content.Intent
import androidx.core.app.ShareCompat
import androidx.core.content.FileProvider
import dev.patrickgold.florisboard.app.settings.advanced.Backup
import java.io.File

/** Lets the user choose who gets [file], which lies in one of the places that res/xml/file_paths.xml opens. */
internal fun shareFile(context: Context, file: File, type: String) {
    val chooser = ShareCompat.IntentBuilder(context)
        .setStream(FileProvider.getUriForFile(context, Backup.FILE_PROVIDER_AUTHORITY, file))
        .setType(type)
        .createChooserIntent()
        .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
    context.startActivity(chooser)
}
