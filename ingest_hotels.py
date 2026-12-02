import argparse
import json
import logging
import os
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from openai import OpenAI
from pymongo import MongoClient

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ingest-hotels")

HOTEL_SEARCH_API = os.getenv(
    "HOTEL_SEARCH_API_URL",
    "https://staging.api.jusbid.in/api/v1/elastic-search/public/hotel/mobile/search",
)

api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1") if os.getenv("OPENROUTER_API_KEY") else None

ai_client = OpenAI(api_key=api_key, base_url=base_url)
EMBED_MODEL = (
    os.getenv("OPENROUTER_EMBEDDING_MODEL")
    or os.getenv("OPENAI_EMBEDDING_MODEL")
    or "openai/text-embedding-3-small"
)

HOTELS_CACHE_PATH = Path("data/hotels_cache.json")


def get_hotels_collection():
    mongo_uri = os.getenv("MONGODB_URI")
    if not mongo_uri:
        return None
    try:
        mongo = MongoClient(
            mongo_uri,
            serverSelectionTimeoutMS=3000,
            tlsAllowInvalidCertificates=True,
        )
        mongo.admin.command("ping")
        db_name = os.getenv("MONGODB_DATABASE", "jusbid_ai")
        coll_name = os.getenv("MONGODB_HOTELS_COLLECTION", "hotels")
        return mongo[db_name][coll_name]
    except Exception as e:
        logger.warning("MongoDB not available (%s). Will save to local hotels cache.", e)
        return None


def fetch_hotels_from_api(
    city: str = "",
    country: str = "",
    checkin: str = "",
    checkout: str = "",
    rooms: int = 1,
    adults: int = 2,
    children: int = 0,
    count: int = 50,
) -> List[Dict[str, Any]]:
    """Fetches paginated hotel data from the JusBid staging search API."""
    all_items: List[Dict[str, Any]] = []
    page = 1

    while True:
        params: Dict[str, Any] = {
            "page": page,
            "count": count,
            "rooms": rooms,
            "noOfAdults": adults,
            "noOfChildren": children,
        }
        if city:
            params["city"] = city
        if country:
            params["country"] = country
        if checkin:
            params["arrival"] = checkin
        if checkout:
            params["departure"] = checkout

        query_str = urllib.parse.urlencode(params)
        url = f"{HOTEL_SEARCH_API}?{query_str}"
        logger.info("Fetching hotels from: %s", url)

        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        data = payload.get("data") or {}
        items = data.get("items") or []
        if not items:
            break

        all_items.extend(items)
        pagination = data.get("pagination") or {}
        total_pages = pagination.get("totalPages", 1)
        if page >= total_pages:
            break
        page += 1

    logger.info("Fetched %d total hotels from API.", len(all_items))
    return all_items


def normalize_hotel_record(item: Dict[str, Any]) -> Dict[str, Any]:
    """Converts a raw API hotel object into a clean, searchable record."""
    hotel_id = str(item.get("_id") or item.get("property_id") or "")
    name = item.get("name", "Unnamed Hotel")
    address = item.get("address") or {}
    city = address.get("city", "")
    state = address.get("state", "")
    country = address.get("country", "")
    street = address.get("street", "")
    zip_code = address.get("zipCode", "")

    amenities_raw = item.get("amenities") or []
    amenities = [
        a.get("amenity_name")
        for a in amenities_raw
        if isinstance(a, dict) and a.get("amenity_name")
    ]

    room_price = item.get("room_price") or {}
    room_name = room_price.get("room_name") or room_price.get("name") or "Standard Room"
    rate_plan = room_price.get("rate_plan_name") or room_price.get("rate_plan") or ""
    base_price = room_price.get("base_price")
    actual_price = room_price.get("actual_price") or base_price
    taxes = room_price.get("taxes")
    total_amount = room_price.get("total_amount")
    bid_price = room_price.get("bid_price") if room_price.get("is_bid") else None
    discount_pct = room_price.get("discount_percentage") or item.get("discount_percentage")
    inclusions = room_price.get("inclusions") or []
    available_rooms = room_price.get("available_rooms") or item.get("available_rooms")

    star_rating = item.get("starRating")
    rating = item.get("rating")
    review_count = item.get("review_count", 0)
    description = (item.get("description") or "").strip()
    cancellation = item.get("cancellation")
    landmarks = item.get("landmarks") or []
    landmark_names = [
        lm.get("name") if isinstance(lm, dict) else str(lm)
        for lm in landmarks
    ]

    # Build clean natural-language text for embedding & RAG
    lines = [
        f"Hotel Name: {name}",
        f"Location: {', '.join(p for p in [street, city, state, country, zip_code] if p)}",
    ]
    if star_rating:
        lines.append(f"Star Rating: {star_rating}-star")
    if rating is not None:
        lines.append(f"Guest Rating: {rating}/5 ({review_count} reviews)")
    if description:
        lines.append(f"Description: {description}")
    if room_name:
        lines.append(f"Featured Room: {room_name}")
    if rate_plan:
        lines.append(f"Meal / Rate Plan: {rate_plan}")
    if actual_price is not None:
        price_str = f"₹{actual_price}"
        if total_amount is not None:
            price_str += f" (Total with taxes: ₹{total_amount})"
        lines.append(f"Price per night: {price_str}")
    if bid_price is not None:
        lines.append(f"JusBid Quick-Bid Price: ₹{bid_price} ({discount_pct or 0}% off)")
    if available_rooms is not None:
        lines.append(f"Available Rooms: {available_rooms}")
    if amenities:
        lines.append(f"Amenities: {', '.join(amenities)}")
    if inclusions:
        lines.append(f"Inclusions: {', '.join(str(i) for i in inclusions)}")
    if landmark_names:
        lines.append(f"Nearby Landmarks: {', '.join(landmark_names)}")
    if cancellation:
        lines.append(f"Cancellation Policy: {cancellation}")

    searchable_text = "\n".join(lines)

    return {
        "_id": hotel_id,
        "hotel_id": hotel_id,
        "property_id": str(item.get("property_id") or hotel_id),
        "name": name,
        "city": city,
        "state": state,
        "country": country,
        "street": street,
        "star_rating": star_rating,
        "rating": rating,
        "review_count": review_count,
        "description": description,
        "amenities": amenities,
        "room_name": room_name,
        "rate_plan": rate_plan,
        "actual_price": actual_price,
        "taxes": taxes,
        "total_amount": total_amount,
        "bid_price": bid_price,
        "discount_percentage": discount_pct,
        "available_rooms": available_rooms,
        "inclusions": inclusions,
        "cancellation": cancellation,
        "is_available": item.get("isAvailable", True),
        "text": searchable_text,
    }


def ingest_hotels(
    city: str = "",
    country: str = "",
    checkin: str = "",
    checkout: str = "",
    rooms: int = 1,
    adults: int = 2,
    children: int = 0,
) -> List[Dict[str, Any]]:
    raw_items = fetch_hotels_from_api(
        city=city,
        country=country,
        checkin=checkin,
        checkout=checkout,
        rooms=rooms,
        adults=adults,
        children=children,
    )
    if not raw_items:
        logger.warning("No hotels returned from API.")
        return []

    collection = get_hotels_collection()
    records: List[Dict[str, Any]] = []

    for item in raw_items:
        rec = normalize_hotel_record(item)
        try:
            emb_res = ai_client.embeddings.create(model=EMBED_MODEL, input=rec["text"])
            rec["embedding"] = emb_res.data[0].embedding
        except Exception as e:
            logger.warning("Embedding failed for %s: %s", rec["name"], e)
            rec["embedding"] = None

        records.append(rec)

        if collection is not None:
            try:
                collection.replace_one({"_id": rec["_id"]}, rec, upsert=True)
                logger.info("Indexed hotel in MongoDB: %s (%s)", rec["name"], rec["city"])
            except Exception as e:
                logger.warning("MongoDB upsert failed for %s: %s", rec["name"], e)

    HOTELS_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    HOTELS_CACHE_PATH.write_text(json.dumps(records, indent=2), encoding="utf-8")
    logger.info("Saved %d hotel records to %s", len(records), HOTELS_CACHE_PATH)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch hotel data from JusBid API and store in MongoDB.")
    parser.add_argument("--city", default="", help="Filter by city (e.g. Udaipur)")
    parser.add_argument("--country", default="", help="Filter by country (e.g. India)")
    parser.add_argument("--checkin", default="", help="Check-in date YYYY-MM-DD")
    parser.add_argument("--checkout", default="", help="Check-out date YYYY-MM-DD")
    parser.add_argument("--rooms", type=int, default=1)
    parser.add_argument("--adults", type=int, default=2)
    parser.add_argument("--children", type=int, default=0)
    args = parser.parse_args()

    ingest_hotels(
        city=args.city,
        country=args.country,
        checkin=args.checkin,
        checkout=args.checkout,
        rooms=args.rooms,
        adults=args.adults,
        children=args.children,
    )
