"""Drug-name normalisation, used to join the drug tables on a common key.

Sources name the same drug differently: "Amiodarone", "amiodarone HCl",
"Amiodarone hydrochloride (oral)". Joining on raw text treats those as three
drugs, and a drug that fails to join silently disappears from the substrate
table, which the screen then reads as "not a CYP3A4 substrate" - a missing
match becoming a confident wrong answer.

The normalisation is deliberately conservative: lowercase, drop bracketed
qualifiers, reduce punctuation to spaces, strip trailing salt and hydrate
words. No fuzzy matching, because merging two different drugs is a worse
failure than reporting an unmatched one.
"""

import re

# Salt, counter-ion and hydrate words. Stripped repeatedly from the end, so
# "amiodarone hydrochloride monohydrate" normalises to "amiodarone".
_SALT_WORDS = {
    "hydrochloride", "hcl", "dihydrochloride",
    "hydrobromide", "bromide", "chloride", "iodide",
    "mesylate", "mesilate", "besylate", "besilate", "tosylate", "napsylate",
    "maleate", "fumarate", "succinate", "tartrate", "bitartrate",
    "citrate", "dihydrogencitrate", "lactate", "gluconate", "glucuronate",
    "sulfate", "sulphate", "bisulfate", "hemisulfate",
    "phosphate", "diphosphate", "hydrogenphosphate",
    "acetate", "trifluoroacetate", "propionate", "butyrate", "valerate",
    "benzoate", "salicylate", "stearate", "palmitate", "laurate",
    "oxalate", "malate", "malonate", "carbonate", "bicarbonate",
    "nitrate", "nitrite", "pamoate", "embonate", "xinafoate",
    "furoate", "dipropionate", "undecylenate",
    "sodium", "potassium", "calcium", "magnesium", "zinc", "aluminium",
    "monohydrate", "dihydrate", "trihydrate", "hemihydrate", "hydrate",
    "anhydrous", "base", "free",
}

# Route and brand qualifiers such as "(oral)" or "[Tikosyn]" identify no drug
# and are written inconsistently between sources.
_BRACKETS = re.compile(r"\([^)]*\)|\[[^\]]*\]|\{[^}]*\}")

# Punctuation to spaces, so "co-trimoxazole" and "co trimoxazole" agree.
_NON_ALNUM = re.compile(r"[^a-z0-9 ]+")
_SPACES = re.compile(r"\s+")


def normalize_drug_name(name):
    """Normalise one drug name to a join key, or "" if nothing remains.

    Salt words are stripped only from the end of the name. A leading one is
    part of how the source names the drug, as in "sodium valproate"; stripping
    it would leave "valproate", which still does not match "valproic acid", so
    nothing is gained and a real name can be destroyed.
    """
    if name is None:
        return ""
    text = str(name).lower()
    text = _BRACKETS.sub(" ", text)
    text = _NON_ALNUM.sub(" ", text)
    text = _SPACES.sub(" ", text).strip()
    if not text:
        return ""

    tokens = text.split(" ")
    while len(tokens) > 1 and tokens[-1] in _SALT_WORDS:
        tokens.pop()
    return " ".join(tokens)


def build_name_index(names):
    """Map each join key to the first source name that produced it.

    Lets a matched row be reported under the name its source actually used.
    """
    index = {}
    for name in names:
        key = normalize_drug_name(name)
        if key and key not in index:
            index[key] = name
    return index


def match_report(left_names, right_names):
    """Compare two name lists after normalisation.

    Returns the shared keys and both sets of unmatched keys. Misses are
    returned rather than dropped so they can be inspected by hand.
    """
    left_index = build_name_index(left_names)
    right_index = build_name_index(right_names)
    left_keys = set(left_index)
    right_keys = set(right_index)
    return {
        "matched": sorted(left_keys & right_keys),
        "left_only": sorted(left_keys - right_keys),
        "right_only": sorted(right_keys - left_keys),
        "left_index": left_index,
        "right_index": right_index,
    }
