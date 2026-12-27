"""Universal e-commerce catalog: 18 categories, 70+ brands, 190+ product models.

Supports known-brand MSRP lookup AND universal fallback matching for unknown brands/items.
"""

from __future__ import annotations

from typing import Any

CATEGORY_RISK: dict[str, float] = {
    "Luxury Watches": 0.94,
    "Fragrances & Perfumes": 0.88,
    "Sneakers & Footwear": 0.86,
    "Designer Bags & Accessories": 0.89,
    "Audio & Headphones": 0.82,
    "Smartphones & Tablets": 0.81,
    "Skincare & Cosmetics": 0.78,
    "Eyewear & Sunglasses": 0.79,
    "Smartwatches & Wearables": 0.77,
    "Supplements & Fitness": 0.74,
    "Cameras & Drones": 0.71,
    "Apparel & Outerwear": 0.69,
    "Gaming & Consoles": 0.72,
    "Home Appliances": 0.64,
    "Laptops & Computing": 0.67,
    "Tools & Hardware": 0.62,
    "Toys & Collectibles": 0.66,
    "Kitchen & Cookware": 0.56,
}

# Default MSRP estimates by category for unknown / custom brands
CATEGORY_DEFAULT_MSRP: dict[str, float] = {
    "Luxury Watches": 3500.0,
    "Fragrances & Perfumes": 135.0,
    "Sneakers & Footwear": 145.0,
    "Designer Bags & Accessories": 620.0,
    "Audio & Headphones": 240.0,
    "Smartphones & Tablets": 699.0,
    "Skincare & Cosmetics": 88.0,
    "Eyewear & Sunglasses": 185.0,
    "Smartwatches & Wearables": 329.0,
    "Supplements & Fitness": 64.0,
    "Cameras & Drones": 950.0,
    "Apparel & Outerwear": 190.0,
    "Gaming & Consoles": 399.0,
    "Home Appliances": 420.0,
    "Laptops & Computing": 1150.0,
    "Tools & Hardware": 195.0,
    "Toys & Collectibles": 95.0,
    "Kitchen & Cookware": 180.0,
}

CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "Smartphones & Tablets": ["phone", "iphone", "galaxy", "pixel", "ipad", "tablet", "smartphone", "5g"],
    "Audio & Headphones": ["headphone", "earbud", "airpod", "speaker", "soundbar", "anc", "wireless buds", "microphone"],
    "Laptops & Computing": ["laptop", "macbook", "notebook", "thinkpad", "gpu", "ssd", "monitor", "keyboard", "mouse", "router"],
    "Gaming & Consoles": ["console", "playstation", "xbox", "switch", "controller", "headset", "vr", "steam deck"],
    "Cameras & Drones": ["camera", "lens", "drone", "gopro", "mirrorless", "gimbal", "action cam"],
    "Smartwatches & Wearables": ["smartwatch", "watch", "fitbit", "garmin", "band", "tracker", "ring"],
    "Luxury Watches": ["automatic", "chronograph", "submariner", "swiss", "diver watch", "tourbillon", "sapphire"],
    "Home Appliances": ["vacuum", "air purifier", "hair dryer", "airwrap", "styler", "thermostat", "fan"],
    "Sneakers & Footwear": ["shoe", "sneaker", "boot", "runner", "jordan", "dunk", "samba", "sandal", "loafer"],
    "Designer Bags & Accessories": ["bag", "handbag", "tote", "wallet", "belt", "backpack", "purse", "clutch", "scarf"],
    "Eyewear & Sunglasses": ["sunglass", "eyewear", "frame", "polarized", "aviator", "wayfarer", "glasses"],
    "Apparel & Outerwear": ["jacket", "hoodie", "fleece", "coat", "parka", "shirt", "jeans", "sweater", "vest"],
    "Skincare & Cosmetics": ["serum", "cream", "moisturizer", "foundation", "lipstick", "cleanser", "mascara", "retinol"],
    "Fragrances & Perfumes": ["perfume", "eau de parfum", "cologne", "edt", "edp", "fragrance", "scent", "spray"],
    "Supplements & Fitness": ["whey", "protein", "creatine", "vitamin", "collagen", "pre-workout", "amino", "omega-3"],
    "Toys & Collectibles": ["lego", "figure", "plush", "pop!", "collectible", "card", "doll", "board game"],
    "Tools & Hardware": ["drill", "driver", "saw", "wrench", "battery pack", "multitool", "impact"],
    "Kitchen & Cookware": ["blender", "espresso", "coffee", "dutch oven", "pan", "knife", "mixer", "air fryer", "tumbler"],
}

# 70 major global brands with category, typical flagship MSRP, origin, and models
BRAND_CATALOG: dict[str, dict[str, Any]] = {
    # Smartphones & Tablets
    "Apple": {"category": "Smartphones & Tablets", "msrp": 999.0, "origin": "USA", "models": ["iPhone 16 Pro", "iPad Air M2", "AirPods Pro 2", "MacBook Air M3"]},
    "Samsung": {"category": "Smartphones & Tablets", "msrp": 899.0, "origin": "South Korea", "models": ["Galaxy S25 Ultra", "Galaxy Tab S10", "Galaxy Buds3 Pro"]},
    "Google": {"category": "Smartphones & Tablets", "msrp": 799.0, "origin": "USA", "models": ["Pixel 9 Pro", "Pixel Tablet", "Pixel Buds Pro 2"]},
    "OnePlus": {"category": "Smartphones & Tablets", "msrp": 699.0, "origin": "China", "models": ["OnePlus 13", "OnePlus Pad 2", "Buds Pro 3"]},
    "Xiaomi": {"category": "Smartphones & Tablets", "msrp": 649.0, "origin": "China", "models": ["Xiaomi 15 Ultra", "Pad 7 Pro", "Redmi Note 14 Pro"]},

    # Audio & Headphones
    "Sony": {"category": "Audio & Headphones", "msrp": 399.0, "origin": "Japan", "models": ["WH-1000XM5 Headphones", "WF-1000XM5 Earbuds", "ULT Field 7 Speaker"]},
    "Bose": {"category": "Audio & Headphones", "msrp": 379.0, "origin": "USA", "models": ["QuietComfort Ultra", "SoundLink Max", "Ultra Open Earbuds"]},
    "JBL": {"category": "Audio & Headphones", "msrp": 179.0, "origin": "USA", "models": ["Charge 5 Speaker", "Tour One M3", "Flip 6 Bluetooth"]},
    "Sennheiser": {"category": "Audio & Headphones", "msrp": 349.0, "origin": "Germany", "models": ["Momentum 4 Wireless", "HD 660S2 Studio", "Accentum Plus"]},
    "Beats": {"category": "Audio & Headphones", "msrp": 349.0, "origin": "USA", "models": ["Studio Pro Wireless", "Powerbeats Pro 2", "Pill Speaker"]},
    "Marshall": {"category": "Audio & Headphones", "msrp": 279.0, "origin": "UK", "models": ["Stanmore III Speaker", "Major V Headphones", "Emberton III"]},

    # Laptops & Computing
    "Dell": {"category": "Laptops & Computing", "msrp": 1299.0, "origin": "USA", "models": ["XPS 13 OLED", "Alienware m16", "UltraSharp 4K Monitor"]},
    "Lenovo": {"category": "Laptops & Computing", "msrp": 1199.0, "origin": "China", "models": ["ThinkPad X1 Carbon", "Yoga Pro 9i", "Legion Pro 5"]},
    "ASUS": {"category": "Laptops & Computing", "msrp": 1399.0, "origin": "Taiwan", "models": ["ROG Zephyrus G14", "Zenbook 14 OLED", "ProArt Monitor"]},
    "Logitech": {"category": "Laptops & Computing", "msrp": 129.0, "origin": "Switzerland", "models": ["MX Master 3S Mouse", "G Pro X Superlight 2", "MX Keys S"]},
    "SanDisk": {"category": "Laptops & Computing", "msrp": 149.0, "origin": "USA", "models": ["Extreme Pro 2TB SSD", "Ultra 512GB SDXC", "ImageMate Card"]},

    # Gaming & Consoles
    "PlayStation": {"category": "Gaming & Consoles", "msrp": 499.0, "origin": "Japan", "models": ["PS5 Slim Console", "DualSense Edge Controller", "Pulse Explore"]},
    "Nintendo": {"category": "Gaming & Consoles", "msrp": 349.0, "origin": "Japan", "models": ["Switch OLED Model", "Pro Controller", "Joy-Con Neon Pair"]},
    "Razer": {"category": "Gaming & Consoles", "msrp": 199.0, "origin": "USA", "models": ["DeathAdder V3 Pro", "BlackShark V2 Pro", "Huntsman V3 Pro"]},
    "Meta": {"category": "Gaming & Consoles", "msrp": 499.0, "origin": "USA", "models": ["Quest 3 512GB VR", "Quest 3S Headset", "Ray-Ban Meta Smart"]},

    # Cameras & Drones
    "Canon": {"category": "Cameras & Drones", "msrp": 1499.0, "origin": "Japan", "models": ["EOS R6 Mark II", "PowerShot G7 X III", "RF 24-70mm f/2.8"]},
    "Nikon": {"category": "Cameras & Drones", "msrp": 1699.0, "origin": "Japan", "models": ["Z6 III Mirrorless", "Zf Retro Body", "Nikkor Z 50mm f/1.4"]},
    "DJI": {"category": "Cameras & Drones", "msrp": 759.0, "origin": "China", "models": ["Mini 4 Pro Drone", "Osmo Pocket 3", "Mic 2 Wireless"]},
    "GoPro": {"category": "Cameras & Drones", "msrp": 399.0, "origin": "USA", "models": ["HERO13 Black", "MAX 360 Camera", "Volta Battery Grip"]},

    # Smartwatches & Wearables
    "Garmin": {"category": "Smartwatches & Wearables", "msrp": 549.0, "origin": "USA", "models": ["Fenix 8 Solar", "Forerunner 965", "Venu 3 GPS"]},
    "Fitbit": {"category": "Smartwatches & Wearables", "msrp": 199.0, "origin": "USA", "models": ["Charge 6 Tracker", "Sense 2 Watch", "Versa 4"]},
    "Oura": {"category": "Smartwatches & Wearables", "msrp": 349.0, "origin": "Finland", "models": ["Oura Ring Gen 4", "Ring Horizon Titanium", "Ring Heritage"]},

    # Luxury Watches
    "Rolex": {"category": "Luxury Watches", "msrp": 9500.0, "origin": "Switzerland", "models": ["Submariner Date 41mm", "Datejust 36 Steel", "GMT-Master II"]},
    "Omega": {"category": "Luxury Watches", "msrp": 5600.0, "origin": "Switzerland", "models": ["Speedmaster Moonwatch", "Seamaster Diver 300M", "Aqua Terra"]},
    "TAG Heuer": {"category": "Luxury Watches", "msrp": 3200.0, "origin": "Switzerland", "models": ["Carrera Chronograph", "Monaco Calibre 11", "Aquaracer Pro"]},
    "Seiko": {"category": "Luxury Watches", "msrp": 495.0, "origin": "Japan", "models": ["Prospex Alpinist", "Presage Cocktail Time", "Seiko 5 GMT"]},
    "Casio G-Shock": {"category": "Luxury Watches", "msrp": 220.0, "origin": "Japan", "models": ["GA-B2100 CasiOak", "GMW-B5000 Steel", "Mudmaster GWG"]},

    # Home Appliances
    "Dyson": {"category": "Home Appliances", "msrp": 599.0, "origin": "UK", "models": ["Airwrap Multi-Styler", "Supersonic Nural", "V15 Detect Vacuum"]},
    "Shark": {"category": "Home Appliances", "msrp": 299.0, "origin": "USA", "models": ["FlexStyle Air Styler", "Detect Pro Vacuum", "CryoGlow Mask"]},
    "Philips": {"category": "Home Appliances", "msrp": 249.0, "origin": "Netherlands", "models": ["Sonicare DiamondClean", "OneBlade Pro 360", "Air Purifier 2000i"]},

    # Sneakers & Footwear
    "Nike": {"category": "Sneakers & Footwear", "msrp": 140.0, "origin": "USA", "models": ["Air Jordan 1 High", "Dunk Low Panda", "Air Force 1 '07", "Pegasus 41"]},
    "Adidas": {"category": "Sneakers & Footwear", "msrp": 150.0, "origin": "Germany", "models": ["Samba OG", "Gazelle Indoor", "Ultraboost 5X", "Campus 00s"]},
    "New Balance": {"category": "Sneakers & Footwear", "msrp": 175.0, "origin": "USA", "models": ["990v6 Made in USA", "1906R Silver", "550 White Green"]},
    "ASICS": {"category": "Sneakers & Footwear", "msrp": 160.0, "origin": "Japan", "models": ["GEL-Kayano 31", "GEL-NYC Cream", "Novablast 5"]},
    "Birkenstock": {"category": "Sneakers & Footwear", "msrp": 135.0, "origin": "Germany", "models": ["Boston Suede Clog", "Arizona Oiled Leather", "Madrid Big Buckle"]},
    "UGG": {"category": "Sneakers & Footwear", "msrp": 160.0, "origin": "USA", "models": ["Tasman Slipper", "Classic Ultra Mini", "Lowmel Sneaker"]},

    # Designer Bags & Accessories
    "Louis Vuitton": {"category": "Designer Bags & Accessories", "msrp": 1950.0, "origin": "France", "models": ["Neverfull MM Tote", "Speedy Bandouliere 25", "Pocket Organizer"]},
    "Gucci": {"category": "Designer Bags & Accessories", "msrp": 780.0, "origin": "Italy", "models": ["GG Marmont Belt", "Ophidia Mini Bag", "Ace Sneaker"]},
    "Prada": {"category": "Designer Bags & Accessories", "msrp": 1250.0, "origin": "Italy", "models": ["Re-Nylon Mini Bag", "Saffiano Card Holder", "Monolith Loafer"]},
    "Coach": {"category": "Designer Bags & Accessories", "msrp": 395.0, "origin": "USA", "models": ["Tabby Shoulder Bag 26", "Brooklyn 28 Hobo", "Essential Wallet"]},
    "Stanley": {"category": "Designer Bags & Accessories", "msrp": 45.0, "origin": "USA", "models": ["Quencher H2.0 40oz", "IceFlow Flip Straw", "Classic Vacuum Bottle"]},

    # Eyewear & Sunglasses
    "Ray-Ban": {"category": "Eyewear & Sunglasses", "msrp": 180.0, "origin": "Italy", "models": ["Wayfarer Classic RB2140", "Aviator Polarized", "Clubmaster Classic"]},
    "Oakley": {"category": "Eyewear & Sunglasses", "msrp": 215.0, "origin": "USA", "models": ["Holbrook Prizm", "Sutro Lite Sweep", "Radar EV Path"]},

    # Apparel & Outerwear
    "Patagonia": {"category": "Apparel & Outerwear", "msrp": 229.0, "origin": "USA", "models": ["Better Sweater Fleece", "Torrentshell 3L Jacket", "Nano Puff Vest"]},
    "The North Face": {"category": "Apparel & Outerwear", "msrp": 320.0, "origin": "USA", "models": ["1996 Retro Nuptse", "Denali Fleece", "Antora Rain Jacket"]},
    "Arc'teryx": {"category": "Apparel & Outerwear", "msrp": 400.0, "origin": "Canada", "models": ["Beta LT Jacket", "Atom Hoody", "Gamma Lightweight"]},
    "Lululemon": {"category": "Apparel & Outerwear", "msrp": 118.0, "origin": "Canada", "models": ["Align High-Rise Pant", "Define Jacket Nulu", "Everywhere Belt Bag"]},
    "Ralph Lauren": {"category": "Apparel & Outerwear", "msrp": 110.0, "origin": "USA", "models": ["Custom Slim Polo", "Cable-Knit Sweater", "Oxford Dress Shirt"]},
    "Carhartt": {"category": "Apparel & Outerwear", "msrp": 120.0, "origin": "USA", "models": ["Detroit Jacket", "K87 Pocket Tee", "Acrylic Watch Hat"]},

    # Skincare & Cosmetics
    "La Mer": {"category": "Skincare & Cosmetics", "msrp": 210.0, "origin": "USA", "models": ["Creme de la Mer 30ml", "Treatment Lotion 150ml", "Eye Concentrate"]},
    "Estee Lauder": {"category": "Skincare & Cosmetics", "msrp": 95.0, "origin": "USA", "models": ["Advanced Night Repair", "Double Wear Foundation", "Revitalizing Supreme"]},
    "CeraVe": {"category": "Skincare & Cosmetics", "msrp": 19.0, "origin": "USA", "models": ["Moisturizing Cream 16oz", "Foaming Facial Cleanser", "AM Facial SPF 30"]},
    "Olaplex": {"category": "Skincare & Cosmetics", "msrp": 30.0, "origin": "USA", "models": ["No. 3 Hair Perfector", "No. 7 Bonding Oil", "No. 4 Bond Shampoo"]},
    "The Ordinary": {"category": "Skincare & Cosmetics", "msrp": 14.0, "origin": "Canada", "models": ["Niacinamide 10% + Zinc", "Glycolic Acid 7%", "Hyaluronic Acid 2%"]},

    # Fragrances & Perfumes
    "Dior": {"category": "Fragrances & Perfumes", "msrp": 155.0, "origin": "France", "models": ["Sauvage Eau de Parfum", "Miss Dior Blooming", "Lip Glow Oil"]},
    "Chanel": {"category": "Fragrances & Perfumes", "msrp": 165.0, "origin": "France", "models": ["Bleu de Chanel EDP", "Coco Mademoiselle", "No. 5 Eau de Parfum"]},
    "Creed": {"category": "Fragrances & Perfumes", "msrp": 365.0, "origin": "France", "models": ["Aventus 100ml EDP", "Silver Mountain Water", "Green Irish Tweed"]},
    "Tom Ford": {"category": "Fragrances & Perfumes", "msrp": 240.0, "origin": "USA", "models": ["Oud Wood 50ml", "Tobacco Vanille", "Ombre Leather EDP"]},

    # Supplements & Fitness
    "Optimum Nutrition": {"category": "Supplements & Fitness", "msrp": 74.0, "origin": "USA", "models": ["Gold Standard Whey 5lb", "Micronized Creatine", "Amino Energy"]},
    "Liquid I.V.": {"category": "Supplements & Fitness", "msrp": 26.0, "origin": "USA", "models": ["Hydration Multiplier 16pk", "Sugar-Free Lemon Lime", "Energy Multiplier"]},
    "Therabody": {"category": "Supplements & Fitness", "msrp": 299.0, "origin": "USA", "models": ["Theragun Relief", "Theragun Mini 2.0", "RecoveryAir JetBoots"]},

    # Toys & Collectibles
    "Lego": {"category": "Toys & Collectibles", "msrp": 159.0, "origin": "Denmark", "models": ["Star Wars Millennium Falcon", "Technic Porsche 911", "Icons Concorde"]},
    "Funko": {"category": "Toys & Collectibles", "msrp": 18.0, "origin": "USA", "models": ["Pop! Limited Chase", "Pop! Anime Exclusive", "Soda Collectible"]},
    "Pokemon": {"category": "Toys & Collectibles", "msrp": 55.0, "origin": "Japan", "models": ["Elite Trainer Box", "Booster Display Box", "Ultra Premium Collection"]},

    # Tools & Hardware
    "DeWalt": {"category": "Tools & Hardware", "msrp": 229.0, "origin": "USA", "models": ["20V MAX Brushless Drill", "FlexVolt 6Ah Battery", "Atomic Impact Driver"]},
    "Makita": {"category": "Tools & Hardware", "msrp": 249.0, "origin": "Japan", "models": ["18V LXT Hammer Drill", "XDT19 Impact Driver", "5.0Ah Lithium Battery"]},
    "Milwaukee": {"category": "Tools & Hardware", "msrp": 259.0, "origin": "USA", "models": ["M18 FUEL Combo Kit", "M12 Stubby Impact", "Packout Rolling Box"]},

    # Kitchen & Cookware
    "KitchenAid": {"category": "Kitchen & Cookware", "msrp": 449.0, "origin": "USA", "models": ["Artisan 5-Qt Stand Mixer", "Pro Line Blender", "Food Processor 9-Cup"]},
    "Le Creuset": {"category": "Kitchen & Cookware", "msrp": 395.0, "origin": "France", "models": ["Signature Dutch Oven 5.5qt", "Braiser 3.5qt", "Enameled Skillet"]},
    "Breville": {"category": "Kitchen & Cookware", "msrp": 699.0, "origin": "Australia", "models": ["Barista Express Espresso", "Smart Oven Air Fryer", "Bambino Plus"]},
}

KNOWN_BRANDS: list[str] = list(BRAND_CATALOG.keys())


def infer_category_from_text(title: str, description: str = "") -> str:
    """Guess the closest product category for ANY unknown product listing."""
    blob = f"{title} {description}".lower()
    # First check brand match
    for brand, info in BRAND_CATALOG.items():
        if brand.lower() in blob:
            return info["category"]
    # Then keyword scoring
    best_cat = "Smartphones & Tablets"
    best_hits = 0
    for cat, kws in CATEGORY_KEYWORDS.items():
        hits = sum(1 for kw in kws if kw in blob)
        if hits > best_hits:
            best_hits = hits
            best_cat = cat
    return best_cat if best_hits > 0 else "Apparel & Outerwear"


def detect_brand_in_text(title: str) -> str | None:
    low = (title or "").lower()
    for brand in sorted(KNOWN_BRANDS, key=len, reverse=True):
        if brand.lower() in low:
            return brand
    return None


def get_catalog_stats() -> dict[str, Any]:
    total_models = sum(len(info["models"]) for info in BRAND_CATALOG.values())
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for brand, info in sorted(BRAND_CATALOG.items()):
        by_cat.setdefault(info["category"], []).append({
            "name": brand,
            "msrp": info["msrp"],
            "origin": info["origin"],
            "models": info["models"],
        })
    return {
        "brand_count": len(BRAND_CATALOG),
        "category_count": len(CATEGORY_RISK),
        "model_count": total_models,
        "by_category": by_cat,
    }
