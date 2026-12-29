# 絵を描かせたときの指示文

`char.json` は、このキャラクターの寸法です（単位はmm。靴は、つま先からの距離と高さの表）。`design.jpg` と `side.jpg` は、描かせた絵の靴まわりの白い点を消し、襟の高さを胸像に合わせて数mm〜2cm上げたものです。

画像生成AIに断られた書き方が2つありました。

- **顔の傷:** 頬が裂けた顔の絵は、三面図にするときに暴力表現として断られました。傷のない、肌色と目で見せるゾンビに変えています。
- **灰色の人形:** 裸の体に見える `guide1.png` は断られました。`char.json` に `dress` を書くと、無地の服を着た人形になります。

## portrait（胸像の元の絵）

```
Photorealistic character design portrait, head and shoulders, of an original fictional undead character for a 3D fantasy game: the ghostly conductor of an old night train, about 50 years old. Not based on any existing film, game or actor.
Face: gaunt, long and bony, sharp cheekbones, deeply hollow cheeks and temples, deep-set eyes with dark violet-brown shadows around them, thin nose, dry thin dark grey lips, mouth closed, tired blank expression, head upright, facing the viewer exactly. Skin whole and unbroken everywhere, without any wound: pale grey-green and ochre, dry like old parchment, blotchy, with fine violet-grey veins at the temples, forehead and neck and moss-coloured stains on cheeks and forehead. Both ears complete. Eyes open: clouded milky pale grey-blue irises, each with a small clearly visible dark grey pupil, yellowish whites. Sparse thin eyebrows. Hair: thin short dark grey-brown hair combed back flat, close to the skull, forehead and ears free, no flying strands. No beard.
Clothes: faded, dusty, worn-out dark navy wool conductor's jacket with a low standing collar closed at the neck, single row of tarnished brass buttons, dull ochre piping along the collar edge, frayed seams, moth holes, dried mud stains. No cap, no letters, no badges.
Even soft frontal studio light, plain light grey background, sharp detailed skin texture, no text. Eerie but dignified, no blood, no injuries.
```

## design

```
IMAGE 1 is the character. IMAGE 2 is a layout guide: a mannequin in plain dark-blue and brown clothes with the character's head and the top of his jacket, seen from the front, from his own left side, and from behind.
Draw a photorealistic full-body costume reference sheet of this gaunt undead night-train conductor for a fantasy game, replacing its plain clothes with the complete costume. Keep the layout exactly: LEFT exact front view, MIDDLE exact view of his left side (face points to the left edge), RIGHT exact back view; same camera, same scale, same position, same stance of legs, arms, hands and fingers, same head height as IMAGE 2, on one plain light grey background. Flat orthographic projection, no perspective, whole figure from hair to boot soles visible.
The head, thin hair, low standing collar with ochre piping, tarnished brass buttons and faded dark navy wool are those of IMAGE 1 and IMAGE 2.
Clothes: a worn-out, dusty, faded dark navy wool conductor's jacket, hanging a little loose on his thin body, closed down the middle of the front with one straight row of six tarnished brass buttons, plain set-in sleeves with one thin line of ochre piping a little above the sleeve ends, two plain flap pockets low on the front; the jacket ends at the hips with a frayed, slightly uneven lower edge. Straight, limp grey-brown wool trousers, baggy at the knees, falling straight over the boots to the ankles, their hems frayed and tattered just above the instep. On his LEFT knee a worn-through hole with frayed threads showing the pale grey-green skin of the knee. Cracked, scuffed old black-brown leather lace-up ankle boots with rounded toe, low heel and thick dark sole. Small moth holes, dried mud stains and greenish dust all over the clothes, more towards the hems. Bare, bony, grey-green, veined hands with dark dirty nails, exactly in the pose of the dummy. No cap, no belt, no bag, no lantern, no badges, no letters, nothing in the hands. The skin is whole, no injuries, no blood.
It is one and the same outfit in all three views: every seam, edge, hem, cuff and boot at the same height in each view. The arms hang away from the body exactly like the dummy, with background visible between arm and body, and between the legs. No long loose threads or cloth strips hanging into the background.
Natural wool and leather texture with realistic folds, even soft frontal light, gentle shading, no cast shadows on the floor, no text, no lines between the views.
```

## side

```
Edit this picture: remove the character's near arm completely (the whole sleeve from the shoulder seam down, the sleeve end and the hand), as if the jacket were worn by a tailor's dummy without arms. Paint what was hidden behind the arm: the side panel of the same worn, dusty dark navy wool jacket, with a simple armhole seam closed by plain dark navy wool at the shoulder, a vertical side seam, the whole of the flap pocket, the frayed lower edge running straight on around the hips at the same height, and below it the side of the grey-brown wool trousers with a side seam, the same fabric and folds, continuing down.
Keep everything else exactly where it is, pixel for pixel: the outline of the back, the chest, the buttons, the lower edge, the trousers, the standing collar, the scale, the camera, the plain background and the soft even light. No arm, no hand, no shadow of an arm, no text.
```

## hand

```
IMAGE 1 shows one 3D model of a left hand in four panels: back of the hand, palm, thumb side, little finger side. Paint it as a photorealistic hand of the gaunt fantasy undead conductor of IMAGE 2: dry, bony, pale grey-green and ochre skin of the same tone as his face, fine violet-grey veins and clear tendons on the back, knuckle wrinkles, moss-coloured and brownish stains, palm creases, slightly lighter palm, short dull dark-grey dirty natural fingernails exactly on the fingertips. The skin is whole, no wounds. Keep the outline, finger positions, camera, scale and place of the hand in every panel of IMAGE 1 exactly, on the same plain light grey background. Even soft frontal light, very little shading, no cast shadows. No rings, no sleeve, no text.
```
