@ pacdec.s -- PAC Huffman payload -> AICA ADPCM nibbles, for the AICA's ARM7DI (ARMv3).
@
@ Bitstream: 32-bit little-endian words, MSB first (pac_bitstream.c). `ldr` at a halfword
@ address rotates, so the next 16 stream bits are always the top half of one load.
@
@ Bit buffer: r0 = bits, left-aligned; r1 = (valid bits - LB) << 24, so a SUBS of the
@ code length (from the low byte of the table entry, shifted to the top) sets N when
@ fewer than LB bits are left: BLMI refill, which adds 16.
@
@ Payload table (per voice and mode, 2^LB words, 256-byte aligned), indexed by the
@ next LB bits:   len | nibble byte << 24      (3/4-bit modes: 2 codes per entry)
@                 len | nibble halfword << 16  (2-bit modes: 4 codes per entry)
@ Header table (per voice and previous mode, 2^HB words):  len | region
@ where region is the payload table of the new mode, followed at +4096 by its
@ descriptor: { header table for this mode as the next previous mode, handler }.
@
@ Registers: r0 bits, r1 count, r2 source, r3 payload table, r4 output, r5 entry,
@ r6 index / scratch, r7 output word, r8 header table, r9 blocks left, r10 voice,
@ r11 frames left, r12 scratch.  refill clobbers r6, r12, lr.

    .equ LB, 10                 @ payload code bits (HUFF_MAXLEN)
    .equ HB, 6                  @ header code bits (HDR_MAXLEN)
    .equ PARAMS, 0x10000        @ written by the host (see pacdec_image.py)
    .equ P_FRAMES, 0
    .equ P_SRC, 4
    .equ P_SKIP, 8              @ bits to skip at the first halfword
    .equ P_PAN, 12
    .equ P_VOICES, 16           @ 3 x { output, header table, blocks per frame }
    .equ P_END, 16 + 36

    .text
    .global _start
_start:
    b start
    .rept 7
    b .                         @ no exceptions expected
    .endr

start:
    ldr r10, =PARAMS
    ldr r11, [r10, #P_FRAMES]
    ldr r2, [r10, #P_SRC]
    mov r0, #0
    mov r1, #(-LB << 24)
    bl refill
    bl refill                   @ 32 bits
    ldr r6, [r10, #P_SKIP]
    mov r0, r0, lsl r6
    sub r1, r1, r6, lsl #24
    cmp r1, #0
    bllt refill

frame:
    ldr r10, =PARAMS + P_VOICES
voice:
    ldmia r10, {r4, r8, r9}
block:
    mov r6, r0, lsr #(32 - HB)
    ldr r5, [r8, r6, lsl #2]
    mov r0, r0, lsl r5
    subs r1, r1, r5, lsl #24
    blmi refill
    bic r3, r5, #0xFF
    add r12, r3, #4096
    ldmia r12, {r8, r12}        @ next header table, handler
    mov pc, r12

block_done:
    subs r9, r9, #1
    bne block
    stmia r10, {r4, r8}
    add r10, r10, #12
    ldr r12, =PARAMS + P_END
    cmp r10, r12
    bne voice

    @ pan byte
    mov r5, r0, lsr #24
    mov r0, r0, lsl #8
    subs r1, r1, #(8 << 24)
    blmi refill
    ldr r12, =PARAMS + P_PAN
    ldr r6, [r12]
    strb r5, [r6], #1
    str r6, [r12]

    subs r11, r11, #1
    bne frame
    .word 0xDEADBEEF            @ wren7run stops here

refill:
    ldr r6, [r2], #2            @ top half = next 16 bits
    mov r6, r6, lsr #16
    mov r12, r1, asr #24        @ valid - LB
    rsb r12, r12, #(16 - LB)    @ 16 - valid
    orr r0, r0, r6, lsl r12
    add r1, r1, #(16 << 24)
    mov pc, lr

@ one code group: entry -> r5, bits consumed
.macro CODE
    mov r6, r0, lsr #(32 - LB)
    ldr r5, [r3, r6, lsl #2]
    mov r0, r0, lsl r5
    subs r1, r1, r5, lsl #24
    blmi refill
.endm

@ 3/4-bit modes: 4 entries (2 codes each) per output word
.macro PAIRS n
    .rept \n / 8
    CODE
    orr r7, r5, r7, lsr #8
    CODE
    orr r7, r5, r7, lsr #8
    CODE
    orr r7, r5, r7, lsr #8
    CODE
    bic r5, r5, #0xFF
    orr r7, r5, r7, lsr #8
    str r7, [r4], #4
    .endr
    b block_done
.endm

@ 2-bit modes: 2 entries (4 codes each) per output word
.macro QUADS n
    .rept \n / 8
    CODE
    orr r7, r5, r7, lsr #16
    CODE
    bic r5, r5, #0xFF
    orr r7, r5, r7, lsr #16
    str r7, [r4], #4
    .endr
    b block_done
.endm

@ silence: nibbles 0, 8, 0, 8, ... (bytes 0x80)
.macro SILENCE n
    ldr r5, =0x80808080
    mov r6, r5
    mov r7, r5
    mov r12, r5
    .rept \n / 32
    stmia r4!, {r5, r6, r7, r12}
    .endr
    b block_done
.endm

    .global h_pair32, h_pair64, h_quad32, h_quad64, h_sil32, h_sil64
h_pair32: PAIRS 32
h_pair64: PAIRS 64
h_quad32: QUADS 32
h_quad64: QUADS 64
h_sil32:  SILENCE 32
h_sil64:  SILENCE 64
    .ltorg
