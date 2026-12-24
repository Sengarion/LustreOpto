# SPDX-FileCopyrightText: 2026 Holtackers
# SPDX-License-Identifier: AGPL-3.0-only

"""Writes THIRD_PARTY_NOTICES.md from the licence files of the fetched dependencies.

Run from the project root after configuring, and again whenever a pinned dependency changes:
  python3 -I tools/release/notices.py [build]

It lists what is linked into the plugins (JUCE modules in CMakeLists.txt), so not JUCE's Oboe, ASIO, AAX, LV2, Box2D
or JavaScript code. Catch2 is only in the tests.
"""
import pathlib
import sys

deps = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else 'build') / '_deps'
juce = deps / 'juce-src' / 'modules'
clap = deps / 'clap-juce-extensions-src'
graphics = juce / 'juce_graphics'
codecs = juce / 'juce_audio_formats' / 'codecs'

PARTS = [
    ('VST3 SDK', juce / 'juce_audio_processors_headless/format_types/VST3_SDK/LICENSE.txt'),
    ('CLAP', clap / 'clap-libs/clap/LICENSE'),
    ('clap-helpers', clap / 'clap-libs/clap-helpers/LICENSE'),
    ('clap-juce-extensions', clap / 'LICENSE.md'),
    ('zlib', juce / 'juce_core/zip/zlib/LICENSE'),
    ('HarfBuzz', graphics / 'fonts/harfbuzz/COPYING'),
    ('SheenBidi', graphics / 'unicode/sheenbidi/LICENSE'),
    ('LunaSVG', graphics / 'drawables/lunasvg/LICENSE'),
    ('PlutoVG', graphics / 'drawables/lunasvg/plutovg/LICENSE'),
    ('FreeType (in PlutoVG)', graphics / 'drawables/lunasvg/plutovg/source/FTL.TXT'),
    ('libpng', graphics / 'image_formats/pnglib/LICENSE'),
    ('libjpeg (Independent JPEG Group)', graphics / 'image_formats/jpglib/README'),
    ('libwebp', graphics / 'image_formats/libwebp/COPYING'),
    ('FLAC', codecs / 'flac/Flac Licence.txt'),
    ('Ogg', codecs / 'ogg/COPYING'),
    ('Vorbis', codecs / 'vorbis/COPYING'),
    ('Opus', codecs / 'opus/opus/COPYING'),
    ('opusfile', codecs / 'opus/opusfile/COPYING'),
    ('libopusenc', codecs / 'opus/libopusenc/COPYING'),
]

out = ['# Third-party notices', '',
       'LustreOpto is built with JUCE 9, copyright Raw Material Software Limited, used under the GNU Affero General Public',
       'License, version 3 (see LICENSE.md). The plugins also contain the libraries below, most of them as part of JUCE.', '',
       'This software is based in part on the work of the Independent JPEG Group. Portions of this software are copyright',
       'The FreeType Project (www.freetype.org). All rights reserved.', '']
for name, path in PARTS:
    text = path.read_text(encoding='utf-8', errors='replace').strip()
    if name.startswith('libjpeg'):  # the README's own section headings, underlined with ===
        text = text[text.index('\nLEGAL ISSUES\n====') + 1:text.index('\nREFERENCES\n====')].strip()
    assert text and '```' not in text, name
    out += ['## ' + name, '', '```text', '\n'.join(line.rstrip() for line in text.splitlines()), '```', '']
pathlib.Path('THIRD_PARTY_NOTICES.md').write_text('\n'.join(out), encoding='utf-8')
print('%d licences, %d lines' % (len(PARTS), len(out)))
