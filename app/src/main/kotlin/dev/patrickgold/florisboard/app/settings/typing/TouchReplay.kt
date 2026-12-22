package dev.patrickgold.florisboard.app.settings.typing

import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.rotateRad
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.dp
import dev.patrickgold.florisboard.R
import dev.patrickgold.florisboard.ime.nlp.llm.LoggedKeyboard
import dev.patrickgold.florisboard.ime.nlp.llm.LoggedWord
import dev.patrickgold.florisboard.ime.nlp.llm.ReplayTimes
import kotlin.math.atan2
import org.florisboard.lib.compose.stringRes

/**
 * Types [word] once more on a picture of the [keyboard] it was typed on: what the finger covered and which
 * point of it counted, press by press, and at the end which keys the result says were meant. Starts over
 * whenever [replays] changes, and leaves everything standing when it is done.
 */
@Composable
internal fun TouchReplay(word: LoggedWord, keyboard: LoggedKeyboard, replays: Int, modifier: Modifier = Modifier) {
    val times = remember(word) { ReplayTimes(word.taps) }
    val meant = remember(word) { word.meantKeys() }
    val clock = remember(word) { Animatable(0f) }
    LaunchedEffect(word, replays) {
        clock.snapTo(0f)
        clock.animateTo(times.end.toFloat(), tween(times.end, easing = LinearEasing))
    }
    val letters by remember(word) { derivedStateOf { times.lettersAt(clock.value) } }
    val isOver by remember(word) { derivedStateOf { clock.value >= times.outcome } }

    val left = keyboard.keys.minOf { it.left }
    val top = keyboard.keys.minOf { it.top }
    val width = keyboard.keys.maxOf { it.left + it.width } - left
    val height = keyboard.keys.maxOf { it.top + it.height } - top

    val colors = MaterialTheme.colorScheme
    val measurer = rememberTextMeasurer(cacheSize = 64)
    val pressed = "Pressed on a keyboard: ${word.typed}"

    Column(modifier = modifier.fillMaxWidth().padding(top = 8.dp), horizontalAlignment = Alignment.CenterHorizontally) {
        Text(
            text = word.typed.take(letters).ifEmpty { " " } + if (isOver && word.result != word.typed) " → ${word.result}" else "",
            style = MaterialTheme.typography.titleLarge,
        )
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .padding(vertical = 4.dp)
                .clip(MaterialTheme.shapes.small)
                .background(colors.surfaceVariant)
                .padding(4.dp)
                .semantics { contentDescription = pressed },
        ) {
            Canvas(modifier = Modifier.fillMaxWidth().aspectRatio(width / height)) {
                val unit = size.width / width
                val label = TextStyle(color = colors.onSurface, fontSize = (unit * 0.34f).toSp())
                for (key in keyboard.keys) {
                    drawKey(key, left, top, unit, colors.surface)
                    val char = key.code.takeIf { it > 32 }?.toChar() ?: continue
                    val text = measurer.measure(char.toString(), label)
                    // High up, as the middle is where the finger aims and its mark will be.
                    val middle = Offset((key.centerX - left) * unit, (key.top + key.height * 0.24f - top) * unit)
                    drawText(text, topLeft = middle - Offset(text.size.width / 2f, text.size.height / 2f))
                }
            }
            // Apart from the keys, which stand still.
            Canvas(modifier = Modifier.fillMaxWidth().aspectRatio(width / height)) {
                val unit = size.width / width
                val now = clock.value
                fun place(x: Float, y: Float) = Offset((x - left) * unit, (y - top) * unit)

                for ((i, tap) in word.taps.withIndex()) {
                    val since = now - times.presses[i]
                    if (since < 0f) break
                    val down = FastOutSlowInEasing.transform((since / ReplayTimes.PRESS).coerceAtMost(1f))
                    // The last one stands out, those before it fade into the background.
                    val fresh = 1f - ((now - (times.presses.getOrNull(i + 1) ?: times.outcome)) / ReplayTimes.PRESS).coerceIn(0f, 1f)
                    keyboard.find(tap.key.first())?.let { drawKey(it, left, top, unit, colors.primary.copy(alpha = 0.10f + 0.30f * fresh * down)) }
                    val x = tap.x ?: continue
                    val y = tap.y ?: continue
                    val point = place(x, y)
                    if (tap.isClose) {
                        keyboard.find(tap.neighbour!!.first())?.let { drawKey(it, left, top, unit, MEANT.copy(alpha = down), Stroke(unit * 0.03f)) }
                    }
                    if (tap.major != null) {
                        val area = Size((tap.minor ?: tap.major) * unit, tap.major * unit) * (0.4f + 0.6f * down)
                        rotateRad(tap.angle, point) {
                            val corner = point - Offset(area.width / 2, area.height / 2)
                            drawOval(colors.primary.copy(alpha = (0.15f + 0.15f * fresh) * down), corner, area)
                            drawOval(colors.primary.copy(alpha = (0.4f + 0.6f * fresh) * down), corner, area, style = Stroke(unit * 0.02f))
                        }
                    }
                    drawCircle(colors.surface, unit * 0.10f * down, point)
                    drawCircle(colors.primary, unit * 0.075f * down, point)
                }

                val shown = ((now - times.outcome) / ReplayTimes.OUTCOME).coerceIn(0f, 1f)
                if (shown > 0f) {
                    for ((i, key) in meant) {
                        val tap = word.taps[i]
                        drawKey(key, left, top, unit, MEANT.copy(alpha = 0.30f * shown))
                        drawArrow(place(tap.x!!, tap.y!!), place(key.centerX, key.centerY), shown, MEANT, unit)
                    }
                }
            }
        }
        Text(
            text = stringRes(if (word.taps.any { it.major != null }) R.string.decision_log__legend_area else R.string.decision_log__legend_point) +
                if (meant.isEmpty()) "" else " " + stringRes(R.string.decision_log__legend_meant),
            style = MaterialTheme.typography.bodySmall,
        )
    }
}

/** The key that was near or meant. No colour of the theme, because it has to stand out from all of them, light and dark. */
private val MEANT = Color(0xFFE07B00)

private fun DrawScope.drawKey(
    key: LoggedKeyboard.Key, left: Float, top: Float, unit: Float, color: Color,
    style: androidx.compose.ui.graphics.drawscope.DrawStyle = androidx.compose.ui.graphics.drawscope.Fill,
) = drawRoundRect(
    color = color,
    topLeft = Offset((key.left - left) * unit, (key.top - top) * unit),
    size = Size(key.width * unit, key.height * unit),
    cornerRadius = CornerRadius(unit * 0.1f),
    style = style,
)

/** [part] of the way from [from] to [to]. */
private fun DrawScope.drawArrow(from: Offset, to: Offset, part: Float, color: Color, unit: Float) {
    val tip = from + (to - from) * part
    val thick = unit * 0.05f
    drawLine(color, from, tip, thick)
    val direction = atan2(to.y - from.y, to.x - from.x)
    for (side in listOf(-1, 1)) {
        val angle = direction + side * 2.6f
        drawLine(color, tip, tip + Offset(kotlin.math.cos(angle), kotlin.math.sin(angle)) * (unit * 0.16f * part), thick)
    }
}
