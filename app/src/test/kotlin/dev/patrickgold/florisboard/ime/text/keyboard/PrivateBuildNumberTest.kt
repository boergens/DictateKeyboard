/*
 * Copyright (C) 2026 The FlorisBoard Contributors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 */

package dev.patrickgold.florisboard.ime.text.keyboard

import io.kotest.core.spec.style.FunSpec
import io.kotest.matchers.nulls.shouldBeNull
import io.kotest.matchers.shouldBe

class PrivateBuildNumberTest : FunSpec({
    test("a private build shows its number") {
        privateBuildNumber("6.5.1-private.1006") shouldBe "1006"
    }

    test("no other build shows anything") {
        privateBuildNumber("6.5.1").shouldBeNull()
        privateBuildNumber("6.5.1-fold.16").shouldBeNull()
        privateBuildNumber("6.5.1-debug+8c98f51e").shouldBeNull()
    }
})
