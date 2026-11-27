"""API FastAPI : /geocode, /estimate, /comparables (spécification §5).

Lancement : uv run uvicorn estimateur_dvf.api.main:app --reload
"""

from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from estimateur_dvf.ingestion.geocodage import geocoder
from estimateur_dvf.pipeline import Bien, HorsCouverture, Zone, charger_zone, estimer_bien

app = FastAPI(title="Estimateur DVF", version="0.1.0")


@app.middleware("http")
async def noindex(request, call_next):  # type: ignore[no-untyped-def]
    resp: Response = await call_next(request)
    resp.headers["X-Robots-Tag"] = "noindex, nofollow"  # CGU DVF
    return resp


@app.get("/robots.txt", include_in_schema=False)
def robots() -> Response:
    return Response("User-agent: *\nDisallow: /\n", media_type="text/plain")


class EstimateIn(BaseModel):
    adresse: str
    type_local: str = Field(pattern="^(Maison|Appartement)$")
    surface: float = Field(gt=8, le=1000)
    pieces: int = Field(ge=1, le=30)
    terrain: float | None = None
    a_dependance: bool = False
    etiquette_dpe: str | None = None
    energie_chauffage: str | None = None
    installation: str | None = None
    periode: str | None = None


@lru_cache(maxsize=8)
def _zone(code_insee: str, lat: float, lon: float, dep: str) -> Zone:
    return charger_zone(lat, lon, code_insee, dep)


def _run(body: EstimateIn):  # type: ignore[no-untyped-def]
    res = geocoder(body.adresse, limit=1)
    if not res:
        raise HTTPException(404, "Adresse introuvable")
    a = res[0]
    try:
        z = _zone(a.code_insee, round(a.lat, 3), round(a.lon, 3), a.code_departement)
        b = Bien(a.lat, a.lon, body.type_local, body.surface, body.pieces, body.terrain, body.a_dependance,
                 body.etiquette_dpe, body.energie_chauffage, body.installation, body.periode)
        return a, estimer_bien(z, b)
    except HorsCouverture as e:
        raise HTTPException(422, str(e)) from e


@app.get("/geocode")
def geocode(q: str) -> list[dict]:
    return [a.__dict__ for a in geocoder(q)]


@app.post("/estimate")
def estimate(body: EstimateIn) -> dict:
    a, e = _run(body)
    return {
        "adresse": a.label,
        "prix": round(e.prix, -3),
        "fourchette_80": [round(e.prix_bas, -3), round(e.prix_haut, -3)],
        "prix_m2": round(e.ppm2, -1),
        "methode": e.methode,
        "confiance": {"score": e.confiance, "niveau": e.confiance_label},
        "n_comparables": e.n_comparables,
        "effet_dpe": e.effet_dpe,
        "alertes": e.alertes,
        "date_reference": e.date_ref.isoformat(),
    }


@app.post("/comparables")
def comparables(body: EstimateIn) -> list[dict]:
    _, e = _run(body)
    return e.comparables.to_dicts()
