# Model 1: gold test set review

The gold test set has 176 images: 25% of the 705 usable photos, chosen by group-aware split so that no look-alike of a gold image is used for training. Its labels decide the final score, so every image was checked.

## How it was reviewed

- **Who checked:** an AI vision review, not a person. Six parallel reviewers each opened about 30 images and compared each one to its folder label. The task lead re-checked the only verdicts that change the score.
- **Rules:**
  - Keep the label when the condition is visible.
  - Relabel only with strong visual evidence.
  - Drop only unusable images.
  - Never guess: doubtful cases keep their label and are listed below for a person to check.
- **Where the result lives:** `data/processed/rgb_condition/gold_review.csv` (the `verified_label` and `notes` columns), which is git-ignored and built from the dataset.

## Result

- **Kept:** 158 images.
- **Relabelled:** 1. `Electrical-damage/Electrical (41).jpg` changes from electrical_damage to physical_damage. It shows impact holes with spiderweb glass cracks and no burn marks.
- **Dropped:** 0. One reviewer proposed dropping the collage `Electrical (79).jpg`. The lead kept it instead, because most of its tiles do show electrical symptoms, and dropping a hard image on a judgment call could inflate the score. It is listed as uncertain below.
- **Uncertain (label kept, needs a person):** 17.

Final gold class counts:

- clean 45
- dusty 44
- bird_drop 32
- snow_covered 24
- electrical_damage 18
- physical_damage 13

## Uncertain cases: please check by hand

Open `data/processed/rgb_condition/gold_review.html`. For each image below, edit `gold_review.csv`:

- Correct label: leave `verified_label` empty.
- Wrong label: write the right class.
- Unusable image: write `drop`.

Then re-run the evaluation (README, "Other commands").

**Dusty**
- `Dusty/Dust (33).jpg`: distant house shot; no dust visible, may be clean.
- `Dusty/Dust (19).jpg`: panels look clean at this resolution.
- `Dusty/Dust (141).jpg`: panels look mostly clean, possibly just washed.
- `Dusty/Dust (101).jpg`: wet, clean-looking panels during washing.
- `Dusty/Dust (111).jpg`: mostly glossy panels with only a faint haze.
- `Dusty/Dust (178).jpg`: rotated and low-resolution; the round splats look like droppings.

**Clean**
- `Clean/Clean (76).jpg`: grey, hazy panels with specks; may be dusty.

**Bird droppings**
- `Bird-drop/New/14.JPG`: leaves, twigs and dirt dominate; droppings not clearly visible.
- `Bird-drop/Bird (177).jpg`: the spots look like lichen or moss.
- `Bird-drop/Bird (149).jpg`: the grime looks like dirt or lichen (small image).
- `Bird-drop/Bird (173).jpg`: a hazy dust film; could be dusty.

**Electrical damage**
- `Electrical-damage/Electrical (51).jpg`: a whitish crackled patch; delamination or cracked glass.
- `Electrical-damage/Electrical (20).jpg`: a diagonal dotted snail trail along a crack; maybe physical damage.
- `Electrical-damage/Electrical (15).jpg`: only faint busbar yellowing, no clear burn.
- `Electrical-damage/Electrical (75).jpg`: snail trails along microcracks; electrical or physical.
- `Electrical-damage/Electrical (17).jpg`: a wavy beaded line, either a snail trail or a small snake.
- `Electrical-damage/Electrical (79).jpg`: a six-tile collage of mostly electrical defects, not a single-panel photo.

Snail trails (brown lines along cell microcracks) are the recurring question. They come from moisture and silver-paste reactions along cracks. This project counts them as electrical_damage only when the cells are browned, so the four snail-trail cases above are a policy decision for you.

## Other observations from the review

- `Snow (100)` and `Snow (77)` look like crops of the same scene. Both are in the gold set, so they don't cause train/test leakage.
- Some images carry watermarks or text overlays: `Dust (115)` ("Bakersfield California"), `Clean (10)` ("Activate Windows"), and several stock-photo marks. Use the Grad-CAM examples to check that the model isn't keying on them.
