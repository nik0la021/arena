"""Broji siva (nedostupna) i slobodna mjesta na upad.hr karti Arene Zagreb i pokazuje razliku.
Gornji prsten (sektori 301-318) počinje se brojati tek kad mu prva mjesta postanu dostupna.
Ne broje se: VIP Loža 1, 2, 4, 6-9, VIP Salon 1, 4, 5, 6, 8, 9, OSI, Klub Arena i VIP Backstage.

Instalacija:  pip install playwright numpy scipy pillow
              playwright install chromium   (ne treba ako je na računalu Microsoft Edge)
Pokretanje:   python upad_pratitelj.py
              python upad_pratitelj.py slika.png   (broji sa spremljene slike, ništa ne sprema)

Povijest se čuva u upad_povijest.json, a karta s označenim promjenama u upad_karta.png.
"""
import io
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import cKDTree

URL = os.getenv("UPAD_URL", "https://www.upad.hr/events/nestali-neno-nincevic-i-hrvatske-ruze")
POVIJEST = Path(__file__).with_name("upad_povijest.json")
KARTA = Path(__file__).with_name("upad_karta.png")
PODACI = Path(__file__).with_name("podaci.json")  # čita ih web stranica

# Područja sa stolovima (x0, y0, x1, y1) kao udio širine i visine arene.
# shortcut: očitano za ovaj raspored Arene, promijeni ako organizator promijeni kartu
STOLOVI = [(.375, .418, .625, .713)]
BACKSTAGE = [(.235, .15, .345, .275), (.665, .15, .775, .275)]  # VIP Backstage lijevo i desno, ne broji se
FAN_PIT = (.365, .25, .635, .415)  # stajanje, nema sjedala
# Dijelovi karte koji se ne broje, kao mnogokuti na istoj skali
ISKLJUCENO = [
    [(0.181, 0.176), (0.237, 0.129), (0.293, 0.106), (0.351, 0.094), (0.351, 0.133), (0.309, 0.138), (0.262, 0.156), (0.204, 0.192)],  # VIP Loža 1 i 2
    [(0.136, 0.231), (0.159, 0.237), (0.159, 0.292), (0.114, 0.292)],  # VIP Loža 4
    [(0.114, 0.324), (0.158, 0.324), (0.158, 0.617), (0.114, 0.617)],  # VIP Loža 6-9
    [(0.312, 0.882), (0.332, 0.890), (0.362, 0.894), (0.496, 0.896), (0.496, 0.905), (0.382, 0.905), (0.337, 0.899), (0.307, 0.889)],  # OSI
    [(0.501, 0.896), (0.594, 0.895), (0.661, 0.893), (0.698, 0.889), (0.702, 0.894), (0.673, 0.900), (0.594, 0.905), (0.501, 0.905)],  # Klub Arena
    [(0.857, 0.767), (0.869, 0.768), (0.857, 0.791), (0.812, 0.839), (0.751, 0.876), (0.702, 0.893), (0.698, 0.889), (0.849, 0.775)],  # VIP Salon 1
    [(0.861, 0.334), (0.886, 0.334), (0.886, 0.438), (0.861, 0.438)],  # VIP Salon 8 i 9
    [(0.861, 0.499), (0.886, 0.499), (0.886, 0.665), (0.861, 0.665)],  # VIP Salon 4, 5 i 6
]

LOZE = [(0.1411, 0.1758), (0.1840, 0.1758), (0.2036, 0.1879), (0.1597, 0.2374), (0.1579, 0.3137), (0.1576, 0.6382), (0.1586, 0.7193), (0.1633, 0.7593), (0.2054, 0.7991), (0.2590, 0.8423), (0.3126, 0.8824), (0.3055, 0.8937), (0.0982, 0.8937), (0.0982, 0.2326)]
STOLICA_ZA_STOLOM = 8  # cijena VIP stola na Upadu je po osobi

# natpisi salona prekrivaju rubna sjedala, pa ih karta ne iscrtava
BEZ_NATPISA = """for (const c of [CanvasRenderingContext2D, OffscreenCanvasRenderingContext2D])
    for (const f of ["fillText", "strokeText"]) {
        const crtaj = c.prototype[f];
        c.prototype[f] = function (tekst, ...ostalo) {
            if (!/VIP Salon/.test(tekst)) return crtaj.call(this, tekst, ...ostalo);
        };
    }"""

def gornji_prsten(rgb):
    """Najveća svijetla cjelina je prsten sektora 301-318, crna crta ga dijeli od ostatka.
    Vraća njegovu masku i okvir; greška ako karta nije učitana."""
    oznake, n = ndimage.label(rgb.max(axis=2) > 90)
    if n:
        i = int(np.bincount(oznake.ravel())[1:].argmax()) + 1
        y, x = ndimage.find_objects(oznake)[i - 1]
        h, w = rgb.shape[:2]
        # dok se karta učitava cijeli je okvir jednobojno svijetao, a prsten zauzima oko trećine
        if x.stop - x.start > .6 * w and y.stop - y.start > .6 * h and (oznake == i).mean() < .6:
            # natpisi loža premošćuju crnu crtu, erozija ih prekida
            k = max(1, round(w / 951))
            jezgra, _ = ndimage.label(ndimage.binary_erosion(oznake == i, iterations=6 * k))
            veliko = int(np.bincount(jezgra.ravel())[1:].argmax()) + 1
            return ndimage.binary_dilation(jezgra == veliko, iterations=7 * k), (x.start, y.start, x.stop, y.stop)
    raise RuntimeError("karta sjedala nije učitana")


def maska(oblici, w=2676, h=3537):
    slika = Image.new("1", (w, h))
    for oblik in oblici:
        ImageDraw.Draw(slika).polygon([(x * w, y * h) for x, y in oblik], fill=1)
    return np.asarray(slika)


def prebroji(rgb):
    """Vraća [[x, y, slobodno, u_gornjem_prstenu]] za svako sjedalo i stol na uvećanoj karti."""
    prsten, (x0, y0, x1, y1) = gornji_prsten(rgb)
    w, h = 2676, 3537  # mjerilo na kojem je sjedalo oko 8 px, a stol oko 35 px
    a = np.asarray(Image.fromarray(rgb[y0:y1, x0:x1]).resize((w, h), Image.LANCZOS)).astype(np.int16)
    zasicenost = np.ptp(a, axis=2)
    obojeno = (a.min(axis=2) < 165) & (a.max(axis=2) > 120)
    sivo = (zasicenost < 14) & (a.max(axis=2) < 229) & (a.min(axis=2) > 185)  # podloga je 237

    def pravokutnik(p):
        return [(p[0], p[1]), (p[2], p[1]), (p[2], p[3]), (p[0], p[3])]

    stolovi = maska(map(pravokutnik, STOLOVI))
    iskljuceno = maska(ISKLJUCENO + [pravokutnik(p) for p in (FAN_PIT, *BACKSTAGE)])
    mjesta = []

    def dodaj(maska_tocaka, slobodno, najmanje, najvise, punoca):
        oznake, _ = ndimage.label(maska_tocaka)
        for i, (sy, sx) in enumerate(ndimage.find_objects(oznake), 1):
            vis, sir = sy.stop - sy.start, sx.stop - sx.start
            if not (najmanje <= vis <= najvise and najmanje <= sir <= najvise and .7 <= vis / sir <= 1.43):
                continue
            if (oznake[sy, sx] == i).sum() < punoca * vis * sir:
                continue  # crte i slova natpisa
            if slobodno and najvise == 12 and np.median(zasicenost[sy, sx][oznake[sy, sx] == i]) < 45:
                continue  # siva slova
            cy, cx = (sy.start + sy.stop) // 2, (sx.start + sx.stop) // 2
            gore = bool(prsten[y0 + cy * (y1 - y0) // h, x0 + cx * (x1 - x0) // w])
            if gore or not iskljuceno[cy, cx]:
                mjesta.append([round(cx / w, 5), round(cy / h, 5), slobodno, gore])

    dodaj(obojeno & ~stolovi, True, 5, 12, .62)
    dodaj(sivo & ~stolovi, False, 5, 12, .62)
    # stol: ispunjen krug s brojem, latice oko njega otvaranje makne
    for puno, slobodno in ((zasicenost > 25, True), ((zasicenost < 14) & (a.max(axis=2) < 226) & (a.min(axis=2) > 130), False)):
        krug = ndimage.binary_opening(ndimage.binary_closing(puno & stolovi, iterations=2), np.ones((3, 3)), iterations=6)
        dodaj(krug, slobodno, 12, 45, .6)
    if sum(not m[3] for m in mjesta) < 3000:
        raise RuntimeError(f"prepoznato samo {len(mjesta)} mjesta, karta nije dobro učitana")
    return mjesta


def slikaj():
    """Vraća (sliku karte, cijene po oznaci kategorije)."""
    from playwright.sync_api import Error, sync_playwright
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Error:  # Playwrightov preglednik nije instaliran, Edge je na svakom Windowsu
            browser = p.chromium.launch(channel="msedge")
        try:
            page = browser.new_page(viewport={"width": 1920, "height": 992})
            page.add_init_script(BEZ_NATPISA)
            page.goto(URL, wait_until="domcontentloaded", timeout=60_000)
            karta = page.locator("main iframe").first
            karta.wait_for(timeout=60_000)
            podaci = json.loads(page.locator("#app").get_attribute("data-page") or "{}")
            cijene = {t["settings"]["category_key"]: {"naziv": t["name"], "cijena": t["price"],
                                                      "komada": t["amount_available"]}
                      for t in podaci.get("props", {}).get("ticket_types", [])}
            # karta uzima širinu roditeljskih elemenata; kad je velika crta svako sjedalo i makne natpise sektora
            page.add_style_tag(content="""header, nav, body > aside { display: none !important }
                div:has(iframe), main:has(iframe) { width: 2850px !important; min-width: 2850px !important;
                max-width: none !important; margin: 0 !important; padding: 0 !important; overflow: visible !important }""")
            page.set_viewport_size({"width": 2850, "height": 4300})
            return snimi(karta, page), cijene
        finally:
            browser.close()


def snimi(karta, page):
    """Slika kartu kad je učitana i kad se prestane mijenjati."""
    prosla, zadnja = None, ""
    for _ in range(25):
        page.wait_for_timeout(2000)
        rgb = np.array(Image.open(io.BytesIO(karta.screenshot())).convert("RGB"))
        if rgb.shape[1] > 2500 and prosla is not None and np.array_equal(rgb, prosla):
            try:
                prebroji(rgb)
                return rgb
            except RuntimeError as greska:
                zadnja = str(greska)
        prosla = rgb
    Image.fromarray(prosla).save(KARTA)
    raise RuntimeError(f"karta se nije učitala ({zadnja or 'nije se povećala ili smirila'}), slika je u {KARTA.name}")


def usporedi(staro, novo):
    """Vraća (prodana, oslobođena) mjesta: ista pozicija, a drugo stanje."""
    stablo = cKDTree([m[:2] for m in staro])
    udaljenost, j = stablo.query([m[:2] for m in novo], distance_upper_bound=.002)
    parovi = [(staro[k], n) for d, k, n in zip(udaljenost, j, novo) if np.isfinite(d)]
    return ([n for s, n in parovi if s[2] and not n[2]],
            [n for s, n in parovi if not s[2] and n[2]])


def ulaznica(m):
    """VIP stol vrijedi 8 mjesta, sjedalo jedno."""
    x0, y0, x1, y1 = STOLOVI[0]
    return STOLICA_ZA_STOLOM if x0 <= m[0] <= x1 and y0 <= m[1] <= y1 else 1


def zbroji(mjesta):
    return {"sivo": sum(ulaznica(m) for m in mjesta if not m[2]),
            "slobodno": sum(ulaznica(m) for m in mjesta if m[2])}


def kategorije(mjesta):
    """Broj ulaznica po Upadovoj oznaci kategorije; gornji prsten još nema cijenu."""
    loze = maska([LOZE])
    broj = {}
    for m in mjesta:
        x, y, _, gore = m
        if gore:
            oznaka = "gore"
        elif ulaznica(m) > 1:
            oznaka = "VST1" if y < .5435 else "VST2" if y < .64 else "VST3"
        else:
            oznaka = "VL" if loze[int(y * loze.shape[0]), int(x * loze.shape[1])] else "DT"
        broj[oznaka] = broj.get(oznaka, 0) + ulaznica(m)
    return broj


def iznos(mjesta, cijene):
    return sum(n * cijene[k]["cijena"] for k, n in kategorije(mjesta).items() if k in cijene)


def eur(broj):
    return f"{broj:,.0f} €".replace(",", ".")


def prsten_otvoren(gore, oslobodena):
    """Je li gornji prsten pušten u prodaju: siva mjesta su dobila boju."""
    # na rubu prstena ima nekoliko obojenih komadića natpisa loža, zato pragovi nisu 1
    return sum(m[3] for m in oslobodena) >= 3 or zbroji(gore)["slobodno"] > 20


def oznaci(rgb, prodana, oslobodena):
    _, (x0, y0, x1, y1) = gornji_prsten(rgb)
    slika = Image.fromarray(rgb)
    crtez = ImageDraw.Draw(slika)
    r = (x1 - x0) * .006
    for popis, boja in ((prodana, "red"), (oslobodena, "lime")):
        for x, y, *_ in popis:
            cx, cy = x0 + x * (x1 - x0), y0 + y * (y1 - y0)
            crtez.ellipse((cx - r, cy - r, cx + r, cy + r), outline=boja, width=max(2, int(r / 4)))
    slika.save(KARTA)


def ispis(provjere):
    z = provjere[-1]
    print(f"\n{z['vrijeme'][8:10]}.{z['vrijeme'][5:7]}. {z['vrijeme'][11:16]}")
    print(f"  Siva mjesta:     {z['sivo']} (VIP stol = 8 mjesta)")
    print(f"  Slobodna mjesta: {z['slobodno']}")
    if "gore" in z:
        if not any("gore" in q for q in provjere[:-1]):
            print("  NOVO: gornji prsten je postao dostupan, od sada se broji.")
        print(f"  Gornji prsten:   {z['gore']['sivo']} sivih, {z['gore']['slobodno']} slobodnih")
    if len(provjere) == 1:
        print("\nPrva provjera je spremljena, razliku vidiš od sljedećeg pokretanja.")
        return
    p = provjere[-2]
    print(f"\nOd prošle provjere ({p['vrijeme'][8:10]}.{p['vrijeme'][5:7]}. {p['vrijeme'][11:16]}): "
          f"{z['prodano']} zauzeto, {z['oslobodeno']} vraćeno u prodaju")
    dani = {}
    for q in provjere:
        dani.setdefault(q["vrijeme"][:10], []).append(q)
    print("\nPo danima     sivo   slobodno     zauzeto     vraćeno     zarada" + ("   gore sivo/slobodno" if "gore" in z else ""))
    for dan, lista in list(dani.items())[-14:]:
        k = lista[-1]
        print(f"  {dan[8:]}.{dan[5:7]}.{k['sivo']:>10}{k['slobodno']:>11}"
              f"{sum(q['prodano'] for q in lista):>12}{sum(q['oslobodeno'] for q in lista):>13}{eur(sum(q.get('zarada', 0) for q in lista)):>11}"
              + (f"{k['gore']['sivo']:>13}/{k['gore']['slobodno']}" if "gore" in k else ""))
    print(f"\nKarta s promjenama (crveno = zauzeto, zeleno = vraćeno u prodaju): {KARTA}")


def ispis_zarade(siva, cijene, provjere):
    print("\nPotencijalna zarada (kao da je svako sivo mjesto prodano, bez naknade Upada)")
    if not cijene:
        print("  Cijene nisu nađene na stranici, zarada se ne može izračunati.")
        return
    for oznaka, komada in sorted(kategorije(siva).items()):
        if oznaka in cijene:
            c = cijene[oznaka]
            print(f"  {c['naziv']:<18}{komada:>13} mjesta x {c['cijena']:g} € = {eur(komada * c['cijena']):>10}")
        else:
            print(f"  Gornji prsten: {komada} mjesta, cijena nije poznata pa nije uračunata")
    print(f"  {'Ukupno siva':<18}{eur(iznos(siva, cijene)):>40}")
    print(f"  {'Sve rasprodano':<18}{eur(sum(c['cijena'] * c['komada'] for c in cijene.values())):>40}")
    if len(provjere) > 1:
        print(f"  {'Od prošle provjere':<18}{eur(provjere[-1]['zarada']):>40}")
        print(f"  {'Od 1. provjere':<18}{eur(sum(q.get('zarada', 0) for q in provjere)):>40}")
    print("  Fan Pit i VIP Salon nisu u sivima jer se na karti ne vidi koliko je prodano.")


def main():
    if len(sys.argv) > 1:
        mjesta = prebroji(np.array(Image.open(sys.argv[1]).convert("RGB")))
        print(zbroji([m for m in mjesta if not m[3]]))
        return
    podaci = json.loads(POVIJEST.read_text()) if POVIJEST.exists() else {}
    if podaci and podaci["url"] != URL:
        sys.exit(f"{POVIJEST.name} pripada drugom događaju, premjesti ga pa pokreni ponovno.")
    print("Učitavam kartu, traje do minute...")
    rgb, cijene = slikaj()
    mjesta = prebroji(rgb)
    prodana, oslobodena = usporedi(podaci["mjesta"], mjesta) if podaci else ([], [])
    provjere = podaci.get("provjere", [])
    gore = [m for m in mjesta if m[3]]
    # jednom otvoren prsten broji se i dalje, i ako se poslije rasproda
    otvoren = bool(provjere and "gore" in provjere[-1]) or prsten_otvoren(gore, oslobodena)
    if not otvoren:
        prodana, oslobodena = ([m for m in popis if not m[3]] for popis in (prodana, oslobodena))
    provjere = provjere + [{
        "vrijeme": datetime.now().isoformat(timespec="minutes"), **zbroji([m for m in mjesta if not m[3]]),
        **({"gore": zbroji(gore)} if otvoren else {}),
        "prodano": sum(map(ulaznica, prodana)), "oslobodeno": sum(map(ulaznica, oslobodena)),
        **({"zarada": iznos(prodana, cijene) - iznos(oslobodena, cijene)} if cijene else {})}]
    oznaci(rgb, prodana, oslobodena)
    privremeno = POVIJEST.with_suffix(".tmp")
    privremeno.write_text(json.dumps({"url": URL, "provjere": provjere, "mjesta": mjesta}))
    privremeno.replace(POVIJEST)
    siva = kategorije([m for m in mjesta if not m[2] and (otvoren or not m[3])])
    PODACI.write_text(json.dumps({
        "dogadaj": URL, "provjere": provjere,
        "kategorije": [{**c, "zauzeto": siva.get(k)} for k, c in cijene.items()]}, ensure_ascii=False), encoding="utf-8")
    ispis(provjere)
    ispis_zarade([m for m in mjesta if not m[2] and (otvoren or not m[3])], cijene, provjere)


if __name__ == "__main__":
    main()
