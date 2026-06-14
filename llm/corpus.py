"""Lecture du corpus FineWeb2 (format : ### DOC ### + en-tete de metadonnees + texte)."""

DOC_SEP = "### DOC ###"


def iter_docs(path):
    """Genere le texte brut de chaque document, metadonnees exclues.

    Format attendu :
        ### DOC ###
        FineWeb2-HQ fra_Latn #1
        ID: ...
        ... (metadonnees jusqu'a la premiere ligne vide)

        texte du document (peut contenir des lignes vides)
        ### DOC ###
        ...
    """
    buf = []
    in_header = False
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.strip() == DOC_SEP:
                if buf:
                    text = "\n".join(buf).strip()
                    if text:
                        yield text
                buf = []
                in_header = True
                continue
            if in_header:
                if line.strip() == "":
                    in_header = False
                continue
            buf.append(line)
    if buf:
        text = "\n".join(buf).strip()
        if text:
            yield text
