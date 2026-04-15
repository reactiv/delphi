"""Canonical venue name mapping for T20 cricket grounds.

Cricsheet data uses inconsistent venue strings for the same physical ground:
- "Venue Name" vs "Venue Name, City" vs "Venue Name, City, Country"
- Punctuation variants ("M Chinnaswamy" vs "M.Chinnaswamy")
- Stadium renames ("Feroz Shah Kotla" → "Arun Jaitley Stadium")

This causes venue statistics (expanding-window avg score, etc.) to reset
when the name changes, losing years of accumulated history.

Maps every known variant to a single canonical name per physical ground.
"""

_VENUE_MAP = {
    # === INDIA ===
    "Wankhede Stadium, Mumbai": "Wankhede Stadium",
    "Eden Gardens, Kolkata": "Eden Gardens",
    "M Chinnaswamy Stadium, Bengaluru": "M Chinnaswamy Stadium",
    "M.Chinnaswamy Stadium": "M Chinnaswamy Stadium",
    "Feroz Shah Kotla": "Arun Jaitley Stadium",
    "Arun Jaitley Stadium, Delhi": "Arun Jaitley Stadium",
    "MA Chidambaram Stadium, Chepauk": "MA Chidambaram Stadium",
    "MA Chidambaram Stadium, Chepauk, Chennai": "MA Chidambaram Stadium",
    "Rajiv Gandhi International Stadium, Uppal": "Rajiv Gandhi International Stadium",
    "Rajiv Gandhi International Stadium, Uppal, Hyderabad": "Rajiv Gandhi International Stadium",
    "Sawai Mansingh Stadium, Jaipur": "Sawai Mansingh Stadium",
    "Narendra Modi Stadium, Ahmedabad": "Narendra Modi Stadium",
    "Sardar Patel Stadium, Motera": "Narendra Modi Stadium",
    "Punjab Cricket Association Stadium, Mohali": "Punjab Cricket Association IS Bindra Stadium",
    "Punjab Cricket Association IS Bindra Stadium, Mohali": "Punjab Cricket Association IS Bindra Stadium",
    "Punjab Cricket Association IS Bindra Stadium, Mohali, Chandigarh": "Punjab Cricket Association IS Bindra Stadium",
    "Barabati Stadium, Cuttack": "Barabati Stadium",
    "Holkar Cricket Stadium, Indore": "Holkar Stadium",
    "Holkar Cricket Stadium": "Holkar Stadium",
    "Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow": "Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium",
    "Maharashtra Cricket Association Stadium, Pune": "Maharashtra Cricket Association Stadium",
    "Dr. Y.S. Rajasekhara Reddy ACA VDCA Cricket Stadium": "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium",
    "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium, Visakhapatnam": "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium",
    "Saurashtra Cricket Association Stadium, Rajkot": "Saurashtra Cricket Association Stadium",
    "Shaheed Veer Narayan Singh International Stadium, Raipur": "Shaheed Veer Narayan Singh International Stadium",
    "Dr DY Patil Sports Academy, Mumbai": "Dr DY Patil Sports Academy",
    "Vidarbha Cricket Association Stadium, Jamtha, Nagpur": "Vidarbha Cricket Association Stadium, Jamtha",
    "JSCA International Stadium Complex, Ranchi": "JSCA International Stadium Complex",
    "Brabourne Stadium, Mumbai": "Brabourne Stadium",
    "Himachal Pradesh Cricket Association Stadium, Dharamsala": "Himachal Pradesh Cricket Association Stadium",
    "Greenfield International Stadium, Thiruvananthapuram": "Greenfield Stadium",
    "Greenfield International Stadium": "Greenfield Stadium",
    "ACA Stadium, Barsapara": "Barsapara Cricket Stadium",
    "Barsapara Cricket Stadium, Guwahati": "Barsapara Cricket Stadium",
    "Maharaja Yadavindra Singh International Cricket Stadium, New Chandigarh": "Maharaja Yadavindra Singh International Cricket Stadium, Mullanpur",

    # === AUSTRALIA ===
    "Brisbane Cricket Ground, Woolloongabba": "Brisbane Cricket Ground, Woolloongabba, Brisbane",
    "Brisbane Cricket Ground": "Brisbane Cricket Ground, Woolloongabba, Brisbane",
    "W.A.C.A. Ground": "Western Australia Cricket Association Ground",
    "Bellerive Oval": "Bellerive Oval, Hobart",
    "Docklands Stadium": "Docklands Stadium, Melbourne",
    "Manuka Oval": "Manuka Oval, Canberra",
    "GMHBA Stadium, South Geelong, Victoria": "GMHBA Stadium, South Geelong, Victoria",
    "Simonds Stadium, South Geelong, Victoria": "GMHBA Stadium, South Geelong, Victoria",
    "Simonds Stadium, South Geelong": "GMHBA Stadium, South Geelong, Victoria",
    "Geelong Cricket Ground": "GMHBA Stadium, South Geelong, Victoria",
    "Aurora Stadium": "Aurora Stadium, Launceston",
    "University of Tasmania Stadium, Launceston": "Aurora Stadium, Launceston",
    "Aurora Stadium, Launceston": "Aurora Stadium, Launceston",
    "International Sports Stadium": "International Sports Stadium, Coffs Harbour",
    "Jade Stadium": "AMI Stadium",

    # === NEW ZEALAND ===
    "Hagley Oval": "Hagley Oval, Christchurch",
    "Eden Park": "Eden Park, Auckland",
    "Eden Park Outer Oval": "Eden Park Outer Oval, Auckland",
    "Seddon Park": "Seddon Park, Hamilton",
    "Basin Reserve": "Basin Reserve, Wellington",
    "Bay Oval": "Bay Oval, Mount Maunganui",
    "McLean Park": "McLean Park, Napier",
    "University Oval": "University Oval, Dunedin",
    "Pukekura Park": "Pukekura Park, New Plymouth",
    "Westpac Stadium": "Sky Stadium, Wellington",
    "Sky Stadium": "Sky Stadium, Wellington",
    "Saxton Oval": "Saxton Oval, Nelson",
    "Molyneux Park": "Molyneux Park, Alexandra",

    # === ENGLAND / WALES / SCOTLAND / IRELAND ===
    "Edgbaston": "Edgbaston, Birmingham",
    "Kennington Oval": "Kennington Oval, London",
    "Trent Bridge": "Trent Bridge, Nottingham",
    "The Rose Bowl": "The Rose Bowl, Southampton",
    "Sophia Gardens": "Sophia Gardens, Cardiff",
    "Old Trafford": "Old Trafford, Manchester",
    "Headingley": "Headingley, Leeds",
    "Lord's": "Lord's, London",
    "Riverside Ground": "Riverside Ground, Chester-le-Street",
    "St Lawrence Ground": "St Lawrence Ground, Canterbury",
    "Grace Road": "Grace Road, Leicester",
    "The Cooper Associates County Ground": "The Cooper Associates County Ground, Taunton",
    "County Ground, New Road": "County Ground, New Road, Worcester",
    "County Ground, New Road, Worcester": "County Ground, New Road, Worcester",
    "Civil Service Cricket Club, Stormont": "Civil Service Cricket Club, Stormont, Belfast",
    "The Village, Malahide": "The Village, Malahide, Dublin",
    "Malahide, Dublin": "The Village, Malahide, Dublin",
    "Grange Cricket Club Ground, Raeburn Place": "Grange Cricket Club Ground, Raeburn Place, Edinburgh",
    "Grange Cricket Club, Raeburn Place": "Grange Cricket Club Ground, Raeburn Place, Edinburgh",
    "Bready": "Bready Cricket Club, Magheramason, Bready",
    "Bready Cricket Club, Magheramason": "Bready Cricket Club, Magheramason, Bready",
    "Kent County Cricket Ground": "The Kent County Cricket Ground",
    "Goldenacre": "Goldenacre, Edinburgh",
    "Merchant Taylors' School Ground": "Merchant Taylors' School Ground, Northwood",
    "Radlett Cricket Club": "Radlett Cricket Club, Radlett",

    # === PAKISTAN / UAE ===
    "Gaddafi Stadium": "Gaddafi Stadium, Lahore",
    "Sheikh Zayed Stadium": "Sheikh Zayed Stadium, Abu Dhabi",
    "Zayed Cricket Stadium": "Zayed Cricket Stadium, Abu Dhabi",
    "ICC Academy": "ICC Academy, Dubai",

    # === SRI LANKA ===
    "R Premadasa Stadium": "R Premadasa Stadium, Colombo",
    "R.Premadasa Stadium, Khettarama": "R Premadasa Stadium, Colombo",
    "Mahinda Rajapaksa International Cricket Stadium, Sooriyawewa": "Mahinda Rajapaksa International Cricket Stadium, Sooriyawewa, Hambantota",

    # === SOUTH AFRICA ===
    "SuperSport Park": "SuperSport Park, Centurion",
    "Newlands": "Newlands, Cape Town",
    "Kingsmead": "Kingsmead, Durban",
    "New Wanderers Stadium": "The Wanderers Stadium, Johannesburg",
    "The Wanderers Stadium": "The Wanderers Stadium, Johannesburg",
    "St George's Park": "St George's Park, Gqeberha",
    "Boland Park": "Boland Park, Paarl",

    # === CARIBBEAN ===
    "Warner Park, Basseterre": "Warner Park, Basseterre, St Kitts",
    "Warner Park, St Kitts": "Warner Park, Basseterre, St Kitts",
    "Queen's Park Oval, Port of Spain, Trinidad": "Queen's Park Oval, Port of Spain",
    "Providence Stadium": "Providence Stadium, Guyana",
    "Sabina Park, Kingston, Jamaica": "Sabina Park, Kingston",
    "Kensington Oval, Bridgetown, Barbados": "Kensington Oval, Bridgetown",
    "Daren Sammy National Cricket Stadium, Gros Islet": "Daren Sammy National Cricket Stadium, Gros Islet, St Lucia",
    "Beausejour Stadium, Gros Islet": "Daren Sammy National Cricket Stadium, Gros Islet, St Lucia",
    "Darren Sammy National Cricket Stadium, St Lucia": "Daren Sammy National Cricket Stadium, Gros Islet, St Lucia",
    "Brian Lara Stadium, Tarouba": "Brian Lara Stadium, Tarouba, Trinidad",
    "Sir Vivian Richards Stadium, North Sound": "Sir Vivian Richards Stadium, North Sound, Antigua",
    "Central Broward Regional Park Stadium Turf Ground": "Central Broward Regional Park Stadium Turf Ground, Lauderhill",
    "Arnos Vale Ground, Kingstown": "Arnos Vale Ground, Kingstown, St Vincent",
    "Windsor Park, Roseau": "Windsor Park, Roseau, Dominica",
    "National Cricket Stadium, St George's": "National Cricket Stadium, St George's, Grenada",
    "National Cricket Stadium, Grenada": "National Cricket Stadium, St George's, Grenada",

    # === BANGLADESH ===
    "Shere Bangla National Stadium": "Shere Bangla National Stadium, Mirpur",
    "Zahur Ahmed Chowdhury Stadium, Chittagong": "Zahur Ahmed Chowdhury Stadium, Chattogram",
    "Zahur Ahmed Chowdhury Stadium": "Zahur Ahmed Chowdhury Stadium, Chattogram",
    "Sheikh Abu Naser Stadium": "Sheikh Abu Naser Stadium, Khulna",

    # === AFRICA (ASSOCIATES) ===
    "Gahanga International Cricket Stadium. Rwanda": "Gahanga International Cricket Stadium, Rwanda",
    "Tafawa Balewa Square Cricket Oval": "Tafawa Balewa Square Cricket Oval, Lagos",
    "Wanderers Cricket Ground": "Wanderers Cricket Ground, Windhoek",
    "United Cricket Club Ground": "United Cricket Club Ground, Windhoek",
    "Queens Sports Club": "Queens Sports Club, Bulawayo",

    # === ASIA (OTHER) ===
    "Mission Road Ground, Mong Kok": "Mission Road Ground, Mong Kok, Hong Kong",
    "Bayuemas Oval": "Bayuemas Oval, Kuala Lumpur",
    "UKM-YSD Cricket Oval": "UKM-YSD Cricket Oval, Bangi",
    "YSD-UKM Cricket Oval, Bangi": "UKM-YSD Cricket Oval, Bangi",
    "Tribhuvan University International Cricket Ground": "Tribhuvan University International Cricket Ground, Kirtipur",
    "Terdthai Cricket Ground": "Terdthai Cricket Ground, Bangkok",
    "Yeonhui Cricket Ground": "Yeonhui Cricket Ground, Incheon",
    "Indian Association Ground": "Indian Association Ground, Singapore",

    # === EUROPE ===
    "Moara Vlasiei Cricket Ground": "Moara Vlasiei Cricket Ground, Ilfov County",
    "National Sports Academy, Sofia": "Vassil Levski National Sports Academy, Sofia",
    "Desert Springs Cricket Ground": "Desert Springs Cricket Ground, Almeria",
    "Sportpark Westvliet": "Sportpark Westvliet, The Hague",
    "Sportpark Westvliet, Voorburg": "Sportpark Westvliet, The Hague",
    "Sportpark Het Schootsveld": "Sportpark Het Schootsveld, Deventer",
    "Sportpark Maarschalkerweerd": "Sportpark Maarschalkerweerd, Utrecht",
    "VRA Ground": "VRA Ground, Amstelveen",

    # === PACIFIC ===
    "Amini Park": "Amini Park, Port Moresby",

    # === AMERICAS ===
    "Grand Prairie Stadium": "Grand Prairie Stadium, Dallas",
    "Church Street Park": "Church Street Park, Morrisville",
    "Maple Leaf North-West Ground": "Maple Leaf North-West Ground, King City",
}


def normalise_venue(venue: str) -> str:
    """Return canonical venue name, or the original if no mapping exists."""
    return _VENUE_MAP.get(venue, venue)
