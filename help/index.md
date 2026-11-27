# NAFRec HTR: text recognition for historical pages

Reads the text of page images with the line detection and the handwriting/print recognition models
of the National Archives of Finland. It is meant for Finnish and Swedish texts from the 1500s to the
1900s, handwritten or printed. Other languages and alphabets (Cyrillic, Arabic, Hebrew, Chinese) are
not recognised well.

This is the same recognition as **Roihu HTR**, but it runs on MessyDesk's own server: you need no
CSC account and your images do not leave the server. On a server without a GPU it is much slower.

### htr

**Recognise text (historical Finnish and Swedish)**

1. Pick an image or a set of images (jpg, png or tif) and open **Crunchers**.
2. Choose **NAFRec HTR** and run **Recognise text**.

For every page you get one file in a new set: `<name>.page.xml` (PAGE XML) with the text and the
position of every text region and line. The file view shows the text; switch it to show the text
on top of the page image. For plain text files, run **PAGE XML to text** (Basic text processing)
on the result set.

What to expect:

- **The first run takes longer**: the models (about 2.3 GB) are loaded once when the service starts
  or is first used.
- **Speed** depends on the server: about a second per page on a GPU, from several seconds to a
  minute per page on a CPU, depending on how much text the page has.
- **A page without text** (a blank page, a plain image) gives a PAGE XML without text lines.
- A page that the model cannot read at all is tried again twice before an error is shown.

Quality: the recognition model has a character error rate of about 3 % on its test data. Expect more
errors on hard handwriting, bad scans and unusual typefaces. Hyphenation marks at line ends are kept
as they are in the text (`¬`, `-`), so join split words yourself.

## External Resources

| Task | Model |
|---|---|
| Text region and line detection | [Kansallisarkisto/rfdetr-textline-textregion-detection-2xl](https://huggingface.co/Kansallisarkisto/rfdetr-textline-textregion-detection-2xl) |
| Text recognition (Finnish, Swedish) | [Kansallisarkisto/multicentury-htr-model](https://huggingface.co/Kansallisarkisto/multicentury-htr-model) (TrOCR, Apache 2.0) |
| Pipeline | [nafrec](https://github.com/Kansallisarkisto-AI/nafrec) by the National Archives of Finland |
