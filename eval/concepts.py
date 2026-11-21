"""Hand-built ground truth: every distinct natureOfBusiness in the feed maps to one business activity (concept).

Descriptions are generated as  activity x language (EN/MS) x optional city.  We strip the city, then look the remaining
text up here.  Relevance for evaluation: 2 = same concept, 1 = same industry, 0 = otherwise.
"""

import re

CITIES = [
    "the Klang Valley",
    "Johor Bahru",
    "Kota Kinabalu",
    "Ipoh",
    "Kuantan",
    "Kuching",
    "Melaka",
    "Penang",
    "Seremban",
]
_CITY_RE = re.compile(r"\s+(?:in|di|across|ke seluruh)\s+(" + "|".join(map(re.escape, CITIES)) + r")$")

# concept -> (industry, english text, malay text or None), all city-stripped
CONCEPTS: dict[str, tuple[str, str, str | None]] = {
    "durian": ("Agriculture", "Durian orchard and fruit export", "Kebun durian dan eksport buah-buahan"),
    "hydroponic": ("Agriculture", "Hydroponic vegetable farming for supermarkets", None),
    "oil_palm": (
        "Agriculture",
        "Oil palm plantation and fresh fruit bunch supply",
        "Ladang kelapa sawit dan pembekalan buah tandan segar",
    ),
    "poultry": ("Agriculture", "Poultry farming and egg production", "Penternakan ayam dan pengeluaran telur"),
    "civil_eng": (
        "Construction",
        "Civil engineering works for roads and drainage",
        "Kerja-kerja kejuruteraan awam jalan dan saliran",
    ),
    "contractor": (
        "Construction",
        "General contractor for residential and commercial buildings",
        "Kontraktor am bangunan kediaman dan komersial",
    ),
    "renovation": (
        "Construction",
        "Renovation and interior fit-out for offices",
        "Pengubahsuaian dan kerja dalaman pejabat",
    ),
    "steel": ("Construction", "Supply and installation of steel structures", None),
    "kindergarten": ("Education", "Private kindergarten and childcare", "Tadika swasta dan taska"),
    "pro_training": ("Education", "Professional training courses in accounting and finance", None),
    "tuition": (
        "Education",
        "Tuition centre for primary and secondary students",
        "Pusat tuisyen untuk pelajar sekolah rendah dan menengah",
    ),
    "bakery": (
        "Food & Beverage",
        "Bakery producing bread, cakes and pastries for retail outlets",
        "Pengeluaran roti dan kek untuk kedai runcit",
    ),
    "catering": (
        "Food & Beverage",
        "Halal catering for corporate events and weddings",
        "Perkhidmatan katering makanan halal untuk majlis",
    ),
    "cafe": ("Food & Beverage", "Operating cafes and coffee shops", "Mengusahakan kedai kopi dan kafe"),
    "restaurant": (
        "Food & Beverage",
        "Restaurant serving Malaysian and Chinese cuisine",
        "Restoran masakan Melayu dan Cina",
    ),
    "frozen_wholesale": ("Food & Beverage", "Wholesale distribution of frozen food to restaurants", None),
    "pharmacy": ("Healthcare", "Community pharmacy and health supplements", "Farmasi komuniti dan makanan tambahan"),
    "dental": ("Healthcare", "Dental clinic and orthodontic services", None),
    "gp_clinic": ("Healthcare", "General practice clinic", "Klinik perubatan am"),
    "eldercare": ("Healthcare", "Home nursing care for the elderly", "Perkhidmatan jagaan warga emas di rumah"),
    "travel": (
        "Hospitality",
        "Travel agency for umrah and inbound tourism",
        "Agensi pelancongan umrah dan pelancongan masuk",
    ),
    "hotel": ("Hospitality", "Boutique hotel", "Hotel butik"),
    "homestay": (
        "Hospitality",
        "Homestay and chalet operations by the beach",
        "Pengusaha homestay dan chalet tepi pantai",
    ),
    "freight": (
        "Logistics",
        "Freight forwarding and customs brokerage at Port Klang",
        "Agensi penghantaran fret dan kastam",
    ),
    "cold_chain": (
        "Logistics",
        "Cold chain transport and storage of frozen goods",
        "Perkhidmatan pengangkutan dan penyimpanan barangan sejuk beku",
    ),
    "parcel": ("Logistics", "Last-mile parcel delivery", "Penghantaran bungkusan"),
    "trucking": ("Logistics", "Trucking services for construction materials", None),
    "furniture": ("Manufacturing", "Manufacture of furniture from rubberwood", "Pembuatan perabot daripada kayu getah"),
    "packaging": (
        "Manufacturing",
        "Manufacture of plastic packaging for food products",
        "Pengilangan bungkusan plastik untuk produk makanan",
    ),
    "gloves": (
        "Manufacturing",
        "Production of rubber gloves for export",
        "Pengeluaran sarung tangan getah untuk eksport",
    ),
    "machining": ("Manufacturing", "Precision machining of metal parts for electronics", None),
    "accounting": (
        "Professional Services",
        "Accounting, tax and company secretarial services",
        "Perkhidmatan perakaunan, cukai dan kesetiausahaan syarikat",
    ),
    "architecture": ("Professional Services", "Architectural design and planning services", None),
    "consulting": ("Professional Services", "Management consulting for SMEs", "Perunding pengurusan untuk PKS"),
    "recruitment": ("Professional Services", "Recruitment and staffing agency", None),
    "grocery": (
        "Retail",
        "Mini market selling groceries and household goods",
        "Kedai runcit barangan keperluan harian",
    ),
    "baby": ("Retail", "Online retail of baby products and toys", "Perniagaan dalam talian produk bayi"),
    "phones": ("Retail", "Retail of mobile phones and accessories", "Penjualan telefon bimbit dan aksesori"),
    "textiles": ("Retail", "Retail of textiles and baju kurung", None),
    "cloud": ("Technology", "Cloud hosting and managed IT services", None),
    "it_support": (
        "Technology",
        "IT support and network installation for offices",
        "Sokongan IT dan pemasangan rangkaian pejabat",
    ),
    "app_dev": ("Technology", "Mobile app development for e-commerce clients", None),
    "acct_software": (
        "Technology",
        "Software development for small business accounting",
        "Pembangunan perisian perakaunan untuk perniagaan kecil",
    ),
}

_LOOKUP: dict[str, tuple[str, str]] = {}
for _cid, (_ind, _en, _ms) in CONCEPTS.items():
    _LOOKUP[_en] = (_cid, "en")
    if _ms:
        _LOOKUP[_ms] = (_cid, "ms")


def split_city(text: str) -> tuple[str, str | None]:
    m = _CITY_RE.search(text)
    return (text[: m.start()], m.group(1)) if m else (text, None)


def label(text: str) -> dict | None:
    """Return {concept, industry, lang, city} for a description, or None if it is not a known activity."""
    core, city = split_city(text)
    hit = _LOOKUP.get(core)
    if hit is None:
        return None
    cid, lang = hit
    return {"concept": cid, "industry": CONCEPTS[cid][0], "lang": lang, "city": city}
