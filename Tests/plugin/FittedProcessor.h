// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

#include "Parameters.h"
#include "PluginProcessor.h"

/** The plugin at Tolerance 0: both channels are the fitted model, whichever units the instance drew.
    For every test whose expected values are the model's. */
struct FittedProcessor final : LustreOptoAudioProcessor
{
    FittedProcessor()
    {
        getValueTreeState().getParameter(lustreopto::params::tolerance)->setValueNotifyingHost(0.0f);
    }
};
