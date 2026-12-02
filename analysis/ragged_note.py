"""The ragged-mask provenance note every generated report carries.

Why this exists. install_ragged_mask_patch() rebuilds the shared attention mask
at this layer's width whenever a policy leaves a different number of entries per
layer. It used to do that by writing zeros of the incoming mask's dtype. That is
correct for the additive float mask eager supplies and wrong for the boolean
mask sdpa supplies, where False means masked, so every narrowed layer attended
to nothing. Under eager the same rebuild erased the causal block over the
forwarded question suffix instead, which is smaller but still wrong.

Two policies leave a ragged cache: PyramidKV and BUZZ. Every other policy keeps
a uniform cache and never reaches the resize, so its rows are untouched.

Which arm a report is reading decides which of the two defects applies, so the
note is parameterised rather than fixed: only the eight kvpress stages set
ATTN_IMPL=sdpa, and every other stage runs eager.
"""

RAGGED_POLICIES = ("pyramidkv", "buzz")

# raggedfix3: this harness's own full, SnapKV and PyramidKV re-measured on the
# corrected mask against ruler-llama-8b-4k-ragged-control, same documents and
# same library pin, so the mask is the only difference between the two.
EAGER_LEAK_SIZE = (
    "The size DEPENDS ON THE CONFIGURATION and must not be assumed small. The "
    "rebuild erased the causal block over the forwarded question, so the cost "
    "scales with how long that question is. Measured by re-running the identical "
    "cell on the corrected patch, with full and SnapKV as anchors because they "
    "keep a uniform cache and never reach the resize: on RULER at 4,096 tokens "
    "the anchors came back identical on 260 of 260 generations each and PyramidKV "
    "moved 52.7 to 52.3, a paired -0.33 with a 95 per cent interval of "
    "[-2.60, +1.60]. On LooGLE shortdep_qa at 16,384 tokens, where the questions "
    "are far longer, the anchors were again identical on 100 of 100 each but "
    "PyramidKV moved 33.7 to 24.8 and BUZZ 6.5 to 2.5. Eight points, not a third "
    "of one. Treat every un-re-measured PyramidKV or BUZZ cell as carrying an "
    "unknown error of up to that order until its own A/B exists."
)


def banner(out, arm="eager", width=70, c="#"):
    """Write the provenance note. `arm` is 'eager', 'sdpa' or 'mixed'.

    Call it before any number, so a reader who runs the script sees the same
    caveat the article carries rather than a bare table. `c` is the comment
    marker: '#' for a text report, '%' for a generated LaTeX table, where a
    '#' would be a syntax error rather than a note.
    """
    def w(text):
        out.write(text.replace("#", c, 1) if text.startswith("#") else text)
    w("# " + "=" * width + "\n")
    w("# PROVENANCE: the ragged-cache attention mask\n")
    w("# " + "=" * width + "\n")
    w("# Only PyramidKV and BUZZ leave a ragged cache. Every other policy below\n"
      "# keeps a uniform cache, never reaches the mask resize, and is unaffected.\n")
    if arm in ("sdpa", "mixed"):
        w("#\n"
          "# sdpa rows (the kvpress stages): the old patch wrote a boolean mask of\n"
          "# zeros, where False means masked, so every narrowed layer attended to\n"
          "# nothing. Those PyramidKV rows are NOT measurements of the policy and\n"
          "# are marked where they appear. ruler-llama-8b-4k-kvpress-maskfixed\n"
          "# supersedes them.\n")
    if arm in ("eager", "mixed"):
        w("#\n"
          "# eager rows (every stage outside kvpress, including these): cached\n"
          "# positions were masked correctly, but the rebuild erased the causal\n"
          "# block over the forwarded question suffix. Re-measured since:\n")
        for line in _wrap(EAGER_LEAK_SIZE, width - 2):
            w("#   " + line + "\n")
        w("#\n"
          "# Sets re-measured on the corrected patch carry ragged_mask in\n"
          "# results/index.json and are named *-maskfixed. A PyramidKV or BUZZ cell\n"
          "# drawn from any other set predates the fix, and the size of the error\n"
          "# there is not known without its own A/B.\n")
    w("# " + "=" * width + "\n")


def _wrap(text, width):
    words, line, out = text.split(), "", []
    for word in words:
        if line and len(line) + 1 + len(word) > width:
            out.append(line)
            line = word
        else:
            line = (line + " " + word).strip()
    if line:
        out.append(line)
    return out
