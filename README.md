# RAM Init Recovery

A Binary Ninja plugin that rebuilds the RAM the startup code of Arm firmware fills before `main()`. On
microcontroller and baseband firmware the initial values of `.data` live in flash, often compressed, and the
startup code copies them into RAM and clears `.bss`. Until that copy is replayed, every RAM global reads as
unknown and tables such as USB descriptors or configuration structures cannot be found at all.

The plugin finds the init data statically, decodes it and creates one memory region per table entry: the bytes
for copied and decompressed entries, a zero fill for zero-init entries. Each region gets a section, a tag and a
`[ram-init]` comment naming the entry that produced it. The initialized data and strings in RAM then become
visible in the linear view and can be typed, and pointers stored in initialized RAM create references.

## Features

- **Arm Compiler (armlink) scatter-load tables** between `Region$$Table$$Base` and `Region$$Table$$Limit`:
  16-byte entries (load address, execution address, size, handler) with copy, zero-init and null handlers and
  both RW data compression formats (format A of `__decompress1`/`__scatterload_decompress`, format B of
  `__decompress2`/`__scatterload_decompress2`). The table is found from its symbols or, in raw images, by scanning
  for the table bounds that `__scatterload` keeps in its literal pool (absolute or relative to the pool), when
  code loads those bounds and then calls through each entry.
- **IAR ILINK `__iar_data_init3` tables**: records of `__iar_zero_init3` (size and destination pairs) and
  `__iar_copy_init3` (size, source offset and destination triples), recognized by routine name or, without
  names, by the shape of the records.
- **GNU/newlib startup**: the `.data` copy and `.bss` fill named by the linker-script symbols of ST-style
  scripts (`_sidata`, `_sdata`, `_edata`, `_sbss`, `_ebss`), CMSIS and Nordic scripts (`__etext`,
  `__data_start__`, `__data_end__`, `__bss_start__`, `__bss_end__`), the Rust `cortex-m-rt` script (`__sidata`,
  `__sdata`, `__edata`, `__sbss`, `__ebss`) and Microchip (Atmel) ASF scripts (`_etext`, `_srelocate`,
  `_erelocate`, `_szero`, `_ezero`), or from the reset handler's literal loads (`.bss` cleared after or before
  `.data`, an empty `.data`, and the stack placed below `.data` as Knurling's `flip-link` does).
- **CMSIS copy and zero tables and the NXP global section table**: the `{source, destination, count}` and
  `{destination, count}` records between `__copy_table_start__`/`__copy_table_end__` and
  `__zero_table_start__`/`__zero_table_end__` (CMSIS `__cmsis_start` and the CMSIS device startup files), and
  between `__data_section_table`/`__data_section_table_end` and `__bss_section_table`/`__bss_section_table_end`
  (MCUXpresso `ResetISR`), from their symbols or from the reset handler's literal loads of the table bounds. Word
  counts (CMSIS 5.6 and later) and byte sizes (older CMSIS startup files, NXP) are told apart by the records;
  a table that fits both readings is reported, not applied.
- **ELF and AXF files**: segments that load at another address than they execute are read from the file at
  their load address, so the startup code's copies and compressed data can be followed; a destination the file
  already fills is skipped when it holds the same bytes and replaced when it holds others (the compressed stream
  of an image built with RW data compression).
- Init routines without symbols are recognized from their instructions (Thumb-2, ARMv6-M Thumb, where masks are
  taken with shift pairs, and A32 code); the table and the routines it recognizes this way are named and typed
  (`ScatterloadEntry`, `IarInitRecord`). A type of that name the view already has is used when it has the same
  members at the same offsets and widths; otherwise it is kept, the table is left untyped and the log says so.
- Strict validation before anything is written: a copy needs its source in the file, compressed data must
  decode to exactly the entry size, destinations that overlap read-only file data are refused, and unrecognized
  or unsupported entries are reported, never guessed.
- One undo group per command, a Markdown report of every table and entry, and a command that removes everything
  the plugin created.

## Installation

Install **RAM Init Recovery** from the Extension Manager (`Plugins > Manage Extensions`), or clone this
repository into your Binary Ninja user plugins folder and restart Binary Ninja. It needs Binary Ninja 6.0 or
later and has no dependencies beyond Python's standard library.

## Usage

Open the image as a **mapped** 32-bit little-endian Arm view: an ELF/AXF file opens that way; a raw `.bin`
needs `Open with Options` with its base address (for example `0x08000000` for STM32 flash) and the platform of
its core: `thumb2` for Cortex-M, `armv7` for Cortex-A and Cortex-R. Then use the commands under
`Plugins > RAM Init Recovery`:

- `Plugins > RAM Init Recovery > Recover RAM Init`: finds and decodes the init tables and startup loops and
  creates the RAM regions. Running it again replaces the regions of the earlier run (its own regions are never
  read as flash).
- `Plugins > RAM Init Recovery > Show Report (No Changes)`: shows what Recover RAM Init would create, without
  changing the view.
- `Plugins > RAM Init Recovery > Decode Table in Selection` (range context menu): reads the selected bytes as an
  armlink or IAR init table. Use it when the table was not found automatically; select exactly the table, from
  `Region$$Table$$Base` to `Region$$Table$$Limit`.
- `Plugins > RAM Init Recovery > Scan Startup Code Here` (address context menu): treats the routine at the
  address as the startup code, reads the table bounds from its literal pool and its GNU copy and fill loops. Use
  it on `__scatterload`, `__iar_data_init3` or a reset handler that the automatic search did not reach.
- `Plugins > RAM Init Recovery > Remove Recovered RAM`: removes the memory regions, sections, tags and
  `[ram-init]` comment lines the plugin created (it asks first in the UI). Names and types it set are kept.

The manual commands add to the regions of earlier runs instead of replacing them. Every command except the
Remove confirmation runs in the background and can be cancelled in the status bar; an analysis finishes before
anything is written, so cancelling it leaves the view unchanged. The edits of one command are made in one undo
group; whether Undo also restores memory regions and metadata was not verified on a Binary Ninja edition that
runs the core, so use Remove Recovered RAM to take the plugin's changes away.

What the plugin creates for each applied entry:

| Item | Name or text |
|---|---|
| Memory region | `ram_init_recover/<toolchain>/<table address>/<entry index>@<destination>` |
| Section | the same name: read-write data semantics, or read-only code semantics for a region made executable (setting `Make copied regions executable`); none where a section of the view already covers the destination (setting `Add sections`) |
| Tag | type `RAM init`, at the destination, naming the table entry |
| Comments | a `[ram-init]` line at the destination and at the table entry or startup code |

The view's metadata key `ram_init_recover.state` records what was created (read it with
`bv.query_metadata("ram_init_recover.state")`); Remove Recovered RAM uses it and also finds regions and sections
by their name prefix, tags by their type and comment lines by their prefix, so it works on databases whose state
was lost.

## Scripting

The analysis can run from a script or the Python console (also headless). Put the plugin folder on `sys.path`
and use the task class the menu commands use:

```python
import sys
sys.path.insert(0, "<user plugins folder>/ram-init-recover")
from ram_init_recover.plugin import RecoverTask

task = RecoverTask(bv, "report")  # "apply" also creates the regions, as Recover RAM Init does
task.start()
task.join()
recovery = task.recovery  # None when the view was refused (the log says why)
```

`task.recovery` is a `Recovery` (`ram_init_recover/core/model.py`): `tables` and `entries` (each entry's
`kind`, `src`, `dst`, `size`, `status` and, for applicable copies, its bytes in `data`) and `warnings`. With
`"report"` the view is not changed. Other modules of the package are internal and may change.

## How it works

1. **Read the view.** The file-backed part of every segment is read in 1 MiB windows. The plugin's own regions
   from earlier runs are cut out, so recovered RAM is never mistaken for flash. For an ELF or AXF file, the
   load images of segments that execute elsewhere are read from the file and placed at their load addresses.
2. **Find the tables.** `Region$$Table$$Base`/`Region$$Table$$Limit` symbols name the table directly. Without
   them, every pair of adjacent 4-aligned words is tried as absolute table bounds and as bounds relative to the
   pair's own address. A candidate becomes an armlink table only if every entry is structurally sound (its
   handler is code, its destination is word aligned, a copy's source is word aligned and in the file), at least
   one handler is recognized by its name or as a zero-init or decompression routine, and executable code loads
   the pair PC-relative and then loads each entry's handler word and calls through it, as `__scatterload` does.
   It becomes an IAR table only if the whole record walk decodes, ends exactly at the limit within 32 records,
   no two items write the same RAM, and code loads the pair and calls through a register. A candidate that
   decodes both ways is reported as ambiguous and not applied. An armlink entry or an IAR record body is
   checked once per scan, however many candidates share it, and the work is bounded by a budget.
3. **Classify the handlers.** A routine named `__scatterload_copy`, `__scatterload_zeroinit`,
   `__scatterload_null`, `__decompress1`, `__decompress2` (or one of their aliases), `__iar_zero_init3` or
   `__iar_copy_init3` is classified by its name. Other armlink handlers are classified from their first 40
   instructions: word loads through `r0` and word stores through `r1` make a copy, a zeroed register stored
   through `r1` a zero-init, byte loads through `r0` with a mask of 7 format A and with a mask of 3 format B
   (`AND` with an immediate, a register holding the constant, or an `LSLS`/`LSRS` pair), a leading `BX LR` a null
   handler. A copy, zero-init or decompression routine must also loop and advance its pointers; a single load
   and store is not a copy routine. Anything else is reported as unrecognized. On Cortex-M (a `thumb2`
   platform, or a vector table at the start of the image) code is decoded as Thumb; otherwise a handler the A32
   rules do not recognize is also read as Thumb.
4. **Decode.** Copies read their source; compressed entries are decoded with strict checks (no zero literal
   count, no back-reference to before the output, exact output size) and an output limit; IAR destinations with
   bit 0 set are relative to the static base (R9) and are only reported.
5. **GNU startup.** The linker symbols name the ranges directly. The reset handler (the entry point,
   `Reset_Handler`, `_start` or the vector table's reset vector) is read for three consecutive literal loads
   holding one address in the file and two RAM addresses (the `.data` copy) with two RAM addresses after or
   before them (the `.bss` fill). With a vector table, the main `.data` and `.bss` ranges must lie below the
   initial stack pointer, or (the stack below the static data, as Knurling's `flip-link` links Rust firmware)
   `.data` must start at the initial stack pointer (within 8 bytes) and `.bss` lie above it; further copies (data
   for CCM or ITCM) may lie anywhere outside the file. A copy that fits only when the stack pointer is ignored is
   reported, not applied. Loads that fit more than one reading are reported, not applied, and startup code that
   writes RAM a table found otherwise also writes is reported and not used. CMSIS and NXP section tables are read
   from their symbols or, without them, from two literal loads bounding 12-byte records followed by the bounds
   of 8-byte records; a table read from code must lie in the file, hold at least one copy and one zero record,
   copy from the file to word-aligned RAM outside the file (not the peripheral or system address ranges) and
   write no byte twice. Each table is read with word counts and with byte sizes (a byte size must be a multiple
   of 4); when both fit, linker symbols naming one of the ranges decide, otherwise the table is reported as
   ambiguous. Ranges the `.data`/`.bss` symbols already name are applied once.
6. **Apply.** One memory region per applicable entry, in the order the startup code runs them; where two
   entries write the same RAM, the later one wins, as at run time, and the report lists the overlap.

## Settings

Under `Settings > RAM Init Recovery`:

| Key | Title | Default | Meaning |
|---|---|---|---|
| `ram_init_recover.addSections` | Add sections | on | Add a section over each recovered region (read-write data; code semantics for regions made executable), unless a section of the view already covers it. |
| `ram_init_recover.annotate` | Name and type tables and handlers | on | Name the table and the init routines recognized from their code (only where no name other than an analysis default exists) and type the table entries. |
| `ram_init_recover.executableCopies` | Make copied regions executable | off | Mark copied and decompressed regions executable, with code section semantics, for code the startup copies into RAM. |
| `ram_init_recover.maxRegionMiB` | Largest region (MiB) | 64 | Entries larger than this (1 to 256) are reported and not applied. |
| `ram_init_recover.showReport` | Show report | on | Show the Markdown report after Recover RAM Init. |

## Limitations

- Only 32-bit little-endian Arm views. The plugin does not detect the base address of a raw image; Binary
  Ninja's base address detection can. When a pool-relative table names handlers that would all be code at
  another base, the report says which base that is.
- The armlink formats (copy, zero-init, null, compression formats A and B) and the IAR init3 tables are decoded
  per the formats as described above and are not yet verified on images built by the Arm or IAR toolchains: the
  tests use synthetic images the test suite builds (startup code, init routines, tables and compressed data
  written for the tests, including the ARMv6-M decompressors). The GNU path was checked on images built locally
  with GCC 14.2 (`arm-none-eabi`, Cortex-M4 and Cortex-M0+, `-O0`, `-Os` and `-O2`, C startup code and an
  ST-style linker script; raw images with and without the linker symbols, and the ELF files); vendor assembly
  startup files are covered only by the synthetic images. The opt-in sample test (`RAM_INIT_RECOVER_SAMPLES`,
  see Development) checks your own images.
- ELF and AXF files built with RW data compression are handled by reading the load images from the file, which
  was checked on synthetic ELF files only.
- Not decoded, only reported: IAR `lz77` and `packbits` initialization (recognized by routine name; the table
  is marked partial from there on), armlink `__decompress0` and other decompressors (BaseSpec's signatures list
  a third Thumb variant of `__scatterload_decompress`, which this plugin reports as unrecognized), IAR entries
  relative to the static base, and armlink tables whose handler words are not absolute addresses. The README of
  flowswitch's elf-data-compress says its LZ77RLE format is the one some IAR and Arm Compiler versions produce;
  IAR `lz77` records are not decoded as format A because no IAR-built image was available to confirm it.
- CMSIS and NXP section tables and the `flip-link` layout are checked on synthetic images only; the order of
  the table bound loads in the reset handler follows the CMSIS and MCUXpresso startup code (copy table bounds,
  then the zero table bounds), and other orders are not recognized without symbols.
- Not covered: C-coded copy loops of a raw image whose literal loads do not follow the shapes above, the
  startup code of an ELF file without its linker symbols (the view already maps `.data`), and big-endian or
  64-bit images.
- Handler recognition without names covers common routine shapes; a handler it does not recognize is reported
  with a hint. Name the routine with its library name (for example `__scatterload_copy`) and run the command
  again. A table found by the scan needs at least one handler recognized as a zero-init or decompression
  routine (or by name), and the code that walks it.
- In ELF/AXF files, destinations the file already fills with the same bytes are skipped (status `backed`).
- A raw image is scanned up to 256 MiB, with budgets on the candidate anchors, the entries and records checked
  and the bytes decoded; zero fills are applied up to 1 GiB in all. The report says when a budget stopped the
  search, and the linker symbols and startup code are still read after a scan budget ran out.
- Further fixed limits, each reported when it is reached: at most 1 GiB of the view's bytes is read; one
  analysis keeps at most 256 tables found by the scan and 16384 entries; an armlink table holds at most 1024
  entries, an IAR table found by the scan at most 32 records (64 KiB for any IAR table), and a CMSIS or NXP
  table at most 256 records per part; at most 16
  references to a scanned table anchor are followed (the report names anchors with more); at most 10000 entries
  get a comment; the view's state records at most 100000 items per list; the log shows at most 50 warnings and
  the report at most 200, each with the count of the rest.

## Prior art

Rebuilding the RAM that startup code fills before `main()` is a familiar step in firmware reverse engineering, and several people worked it out and shared their tools long before this plugin existed. This plugin is a modest, independent helper that brings part of that work to Binary Ninja users. Many thanks to their authors:

- [ghidra-scripts](https://github.com/dojoe/ghidra-scripts) by Joachim Fenkes (dojoe; GNU GPL v3): `keil-ram-init.py` and `keil-decompress.py` replay Arm Compiler (Keil) scatter-loading, including compressed RW data, in Ghidra, starting from the `__scatterload` routine.
- [armkeil-ram-extractor](https://github.com/nviennot/armkeil-ram-extractor) by Nicolas Viennot (MIT license) runs the startup code of a Keil-built firmware image in an emulator and writes the resulting RAM contents to a file.
- [BaseSpec](https://github.com/SysSec-KAIST/BaseSpec) by SysSec Lab, KAIST (MIT license): its IDA script `basespec/scatterload.py` finds the scatter-load table of Shannon baseband images and decodes both armlink decompression formats.
- [shannon_modem_loader](https://github.com/alexander-pick/shannon_modem_loader) by Alexander Pick (MIT license), an IDA Pro loader for Shannon modem images, performs their scatter loading (`shannon_scatterload.py`).
- [ShannonBaseband](https://github.com/grant-h/ShannonBaseband) by Grant Hernandez (MIT license): its Ghidra loader, ShannonLoader, processes the scatter-load entries of Shannon images, including decompression.
- [BaseComp](https://github.com/kaist-hacking/BaseComp) by KAIST Hacking Lab (no license stated) and [radio-to-elf](https://github.com/themmokhtar/radio-to-elf) by themmokhtar (GNU GPL v3) also apply scatter loading to Shannon images, in IDA and in an ELF converter.
- [elf-data-compress](https://github.com/flowswitch/elf-data-compress) by flowswitch (BSD 3-Clause license) and the armcc 5 profile of [Exhume](https://github.com/abedegno/Exhume) by abedegno (MIT license) work on the build side: they produce compressed initialization data of the kind commercial Arm toolchains emit.
- [Firmware Ninja](https://docs.binary.ninja/guide/firmwareninja.html) by Vector 35 (Binary Ninja Ultimate) creates memory ranges from board descriptions, and [binaryninja_cortex](https://github.com/kudelskisecurity/binaryninja_cortex) by Nagravision SA / Kudelski Security (Apache-2.0) maps a RAM segment for Cortex-M images. This plugin fills such RAM ranges with their start values and works alongside both.

What this plugin adds, concretely: it runs inside Binary Ninja, decodes the startup data statically (nothing is emulated), reads Arm Compiler scatter-load tables, IAR `__iar_data_init3` copy and zero tables and GNU `.data`/`.bss` startup loops in one command, and creates one memory region per table entry, tagged with the entry that produced it.

No code from these projects is used; this implementation follows the public Arm Compiler (armlink) scatter-loading documentation and the linker-symbol conventions of the GNU Arm startup files. IAR's C/C++ Development Guide documents the init table concept (`Region$$Table$$Base`/`Region$$Table$$Limit` and `__iar_data_init3`) but not the record layout; the layout decoded here is the one IAR's init routines read, and it is not yet verified on an image built by IAR's toolchain. Arm publishes no specification of the two RW data compression formats; the decoders implement them as BaseSpec's MIT-licensed `basespec/scatterload.py` also decodes them (no code copied), and they are checked against the test suite's independent encoders only. This plugin is not affiliated with or endorsed by Arm, IAR Systems, Samsung, Vector 35 or the authors of these tools.

## Development

The core in `ram_init_recover/core/` uses only the Python standard library and never imports Binary Ninja. The
tests replace Binary Ninja with a stub of its Python API (`tests/fake_binaryninja`), so no Binary Ninja
installation is needed:

```
python -m pip install pytest "coverage[toml]"
python -m coverage run -m pytest tests/ -v
python -m coverage report
```

The report fails below 90% line and branch coverage of the core. No firmware or vendor bytes are stored in the
repository: `tests/fwgen.py` assembles the synthetic images (startup code, init routines, tables and their
expected RAM) from the instruction encodings, and `tests/lzenc.py` holds independent encoders for both
compression formats, so decoding is checked against a second reading of the formats. A seeded fuzz test runs at
least 2000 inputs per parser and per analysis entry point (mutated images split into regions, mutated linker
symbols, and structured floods). By default the hostile-input tests check the work bound functionally: floods of
overlapping candidate tables, decode attempts and destination comparisons end at the work budget (with its note in
the report), the analysis polls for cancellation many times and raises on a cancel request. Their CPU-time
bounds are asserted only when `RAM_INIT_RECOVER_PERF` is `1`. Tests that need something outside the repository
are skipped unless an environment variable turns them on:

| Variable | Effect |
|---|---|
| `RAM_INIT_RECOVER_SAMPLES` | A directory of `<name>.bin` images (or ELF files: `.elf`, `.axf`, `.out`) with `<name>.json` sidecars (base address of a `.bin`, platform, optional symbols and every RAM range the startup code writes, with its SHA-256): checks that exactly these ranges are recovered with these bytes. Prepare the sidecars locally from a map file or a build without data compression; do not commit images. |
| `RAM_INIT_RECOVER_PERF` | `1`: times a full analysis of a 64 MiB synthetic image, and asserts the CPU-time bounds of the hostile-input floods (total time, time between two cancellation polls and from a cancel request to the stop) and of the fuzz tests. Without it the 64 MiB timing is skipped, and the hostile-input and fuzz tests still run and check their results. |
| `BN_PYTHON_API` | Binary Ninja's `python` directory: the API conformance test compares the stub with its sources (the usual install locations are tried without it). |

## License

Third-party material and credits, with thanks:

- `.github/workflows/release.yml` is the release workflow of
  [Vector35/sample_plugin](https://github.com/Vector35/sample_plugin) (MIT license), copied unmodified as its
  header invites; its notice is in `.github/PROVENANCE.md`.
- The stand-in in `tests/fake_binaryninja/` was written for these tests and contains no code of Binary Ninja,
  but it repeats names, signatures and enumeration values of the Binary Ninja Python API
  ([Vector35/binaryninja-api](https://github.com/Vector35/binaryninja-api), MIT license, Copyright (c)
  2015-2026 Vector 35 Inc); its notice is in `tests/fake_binaryninja/PROVENANCE.md`.
- The tests contain no third-party code or data: the synthetic firmware is generated by the tests.

MIT, see [LICENSE](LICENSE).
