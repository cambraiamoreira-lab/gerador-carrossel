import json
import re
from io import BytesIO

import streamlit as st
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFont, ImageOps

# ---------------- CONFIGURAÇÕES ----------------
# O app tenta o primeiro modelo da lista; se falhar, tenta o próximo.
TEXT_MODELS = ["gemini-3.5-flash", "gemini-2.5-flash"]
IMAGE_MODELS = ["gemini-3.1-flash-image", "gemini-3.1-flash-lite-image", "gemini-2.5-flash-image"]

W, H = 1080, 1350  # formato 4:5 do carrossel do Instagram
MARGIN = 90
NAVY = (10, 31, 68)
ORANGE = (255, 122, 0)
WHITE = (255, 255, 255)
SOFT = (222, 230, 242)

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REGULAR = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


# ---------------- FUNÇÕES AUXILIARES ----------------
def get_api_key():
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return ""


def load_font(size, bold=True):
    try:
        return ImageFont.truetype(FONT_BOLD if bold else FONT_REGULAR, size)
    except OSError:
        return ImageFont.load_default(size)


def wrap_text(draw, text, font, max_width):
    lines, current = [], ""
    for word in text.split():
        test = (current + " " + word).strip()
        if draw.textlength(test, font=font) <= max_width:
            current = test
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def call_with_fallback(models, fn):
    last_error = None
    for model in models:
        try:
            return fn(model)
        except Exception as e:  # tenta o próximo modelo
            last_error = e
    raise last_error


# ---------------- IA: TEXTO ----------------
def generate_slides(client, tema, max_photos):
    prompt = f"""Você é especialista em social media para logística internacional e comércio exterior.
Crie um carrossel de Instagram sobre o tema: {tema}

Regras:
- Entre 4 e 8 slides. Você decide a quantidade ideal para o tema.
- Slide 1 é a capa, com título forte que prende a atenção.
- O último slide é uma chamada para ação.
- Cada slide tem título curto (máximo 8 palavras) e texto de apoio (máximo 30 palavras).
- Português do Brasil, tom profissional e direto.
- Não invente dados, números ou promessas. Nada enganoso.
- Marque no máximo {max_photos} slides com "usar_foto": true (os que ganham com uma foto realista).
  Para esses, escreva "prompt_foto" em inglês, descrevendo uma foto realista, sem texto, sem logotipos
  e sem pessoas reconhecíveis. Nos demais, deixe "usar_foto": false e "prompt_foto": "".

Responda SOMENTE com JSON neste formato:
{{"slides": [{{"titulo": "", "texto": "", "usar_foto": false, "prompt_foto": ""}}]}}"""

    def _go(model):
        r = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )
        return r.text

    raw = call_with_fallback(TEXT_MODELS, _go)
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    slides = json.loads(raw)["slides"][:8]

    used = 0  # garante o limite de fotos mesmo se a IA exagerar
    for s in slides:
        if s.get("usar_foto") and used < max_photos:
            used += 1
        else:
            s["usar_foto"] = False
    return slides


# ---------------- IA: FOTO ----------------
def generate_photo(client, photo_prompt):
    full = (
        photo_prompt
        + ". Ultra realistic professional photograph, natural light, vertical 4:5 composition, "
        "no text, no logos, no watermark."
    )

    def _go(model):
        r = client.models.generate_content(model=model, contents=[full])
        for part in r.parts:
            if part.inline_data is not None:
                return Image.open(BytesIO(part.inline_data.data))
        raise ValueError("A IA não devolveu imagem.")

    try:
        return call_with_fallback(IMAGE_MODELS, _go), None
    except Exception as e:
        return None, str(e)[:200]


# ---------------- MONTAGEM DO SLIDE ----------------
def build_slide(slide, number, total, photo, signature):
    if photo is not None:
        base = ImageOps.fit(photo.convert("RGB"), (W, H))
        mask = Image.linear_gradient("L").resize((W, H)).point(lambda p: int(60 + p * 0.75))
        base = Image.composite(Image.new("RGB", (W, H), NAVY), base, mask)
    else:
        base = Image.new("RGB", (W, H), NAVY)

    draw = ImageDraw.Draw(base)
    draw.rectangle([0, 0, W, 16], fill=ORANGE)

    max_w = W - 2 * MARGIN
    max_h = 760 if photo is not None else 1000
    title_size, body_size = 80, 46
    while True:
        tf, bf = load_font(title_size, True), load_font(body_size, False)
        t_lines = wrap_text(draw, slide.get("titulo", ""), tf, max_w)
        b_lines = wrap_text(draw, slide.get("texto", ""), bf, max_w)
        t_h = len(t_lines) * int(title_size * 1.2)
        b_h = len(b_lines) * int(body_size * 1.4)
        block_h = 42 + t_h + 40 + b_h
        if block_h <= max_h or title_size <= 40:
            break
        title_size -= 4
        body_size = max(28, body_size - 2)

    if photo is not None:
        y = H - MARGIN - 80 - block_h
    else:
        y = (H - block_h) // 2 - 20

    draw.rectangle([MARGIN, y, MARGIN + 140, y + 12], fill=ORANGE)
    y += 42
    for line in t_lines:
        draw.text((MARGIN, y), line, font=tf, fill=WHITE)
        y += int(title_size * 1.2)
    y += 40
    for line in b_lines:
        draw.text((MARGIN, y), line, font=bf, fill=SOFT)
        y += int(body_size * 1.4)

    ff = load_font(30, True)
    draw.text((MARGIN, H - MARGIN - 30), signature, font=ff, fill=ORANGE)
    num = f"{number}/{total}"
    draw.text((W - MARGIN - draw.textlength(num, font=ff), H - MARGIN - 30), num, font=ff, fill=ORANGE)

    buf = BytesIO()
    base.save(buf, format="PNG")
    return buf.getvalue()


# ---------------- TELA ----------------
def main():
    st.set_page_config(page_title="Gerador de Carrossel", page_icon="📸")
    st.title("📸 Gerador de Carrossel")
    st.caption("Escreva o tema, a IA monta os slides e você baixa um por um.")

    tema = st.text_area("Tema do carrossel", placeholder="Ex.: 3 erros comuns ao cotar frete marítimo")
    max_photos = st.slider("Máximo de slides com foto realista", 0, 4, 3)
    signature = st.text_input("Assinatura no rodapé", value="MBX CARGO")

    if st.button("Gerar carrossel", type="primary", use_container_width=True):
        api_key = get_api_key()
        if not api_key:
            st.error("Falta a chave GEMINI_API_KEY nos Secrets do Streamlit.")
            st.stop()
        if not tema.strip():
            st.warning("Escreva o tema primeiro.")
            st.stop()

        client = genai.Client(api_key=api_key)
        try:
            with st.spinner("Escrevendo os textos..."):
                slides = generate_slides(client, tema.strip(), max_photos)
        except Exception as e:
            st.error(f"Não consegui gerar o texto: {str(e)[:300]}")
            st.stop()

        pngs = []
        for i, s in enumerate(slides, 1):
            photo = None
            if s.get("usar_foto") and s.get("prompt_foto"):
                with st.spinner(f"Gerando a foto do slide {i}..."):
                    photo, err = generate_photo(client, s["prompt_foto"])
                if photo is None:
                    st.warning(f"A foto do slide {i} falhou ({err}). Usei fundo liso.")
            pngs.append(build_slide(s, i, len(slides), photo, signature))
        st.session_state["pngs"] = pngs

    for i, png in enumerate(st.session_state.get("pngs", []), 1):
        st.image(png, caption=f"Slide {i}")
        st.download_button(
            f"⬇️ Baixar slide {i}",
            data=png,
            file_name=f"slide_{i}.png",
            mime="image/png",
            key=f"dl_{i}",
        )


if __name__ == "__main__":
    main()
