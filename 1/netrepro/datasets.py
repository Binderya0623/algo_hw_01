"""Catalogue of the real-world networks used for Fig. 2 of Tian et al.

Every entry is (category, name, source, key).  All networks are analysed as
simple undirected graphs.  The categories and names follow Supplementary
Tables 1-14 of the paper (Appendix D of arXiv:1609.00094); only the networks
that are freely downloadable are included.
"""
from .graphio import read_ns, read_snap, simplify

REAL_NETWORKS = [
    ("Air traffic", "USairport500", "ns", ("us_airports", "top500_2002")),
    ("Air traffic", "USairport-2010", "ns", ("us_airports", "bts_2010")),
    ("Air traffic", "openflights", "ns", ("openflights", "openflights")),
    ("Road", "RoadNet-CA", "snap", "roadNet-CA"),
    ("Road", "RoadNet-PA", "snap", "roadNet-PA"),
    ("Road", "RoadNet-TX", "snap", "roadNet-TX"),
    ("Power grid", "PG-WestState", "ns", ("power", "power")),
    ("Internet (AS)", "as20000102", "snap", "as20000102"),
    ("Internet (AS)", "oregon1-010331", "snap", "oregon1_010331"),
    ("Internet (AS)", "oregon1-010526", "snap", "oregon1_010526"),
    ("Internet (AS)", "oregon2-010331", "snap", "oregon2_010331"),
    ("Internet (AS)", "oregon2-010526", "snap", "oregon2_010526"),
] + [("Internet (p2p)", f"p2p-Gnutella{x}", "snap", f"p2p-Gnutella{x}")
     for x in ("04", "05", "06", "08", "09", "24", "25", "30", "31")] + [
    ("Electronic circuit", "s838", "ns", ("iscas89_circuits", "s838.1")),
    ("Electronic circuit", "s420", "ns", ("iscas89_circuits", "s420.1")),
    ("World wide web", "stanford.edu", "snap", "web-Stanford"),
    ("World wide web", "nd.edu", "snap", "web-NotreDame"),
] + [("Food web", x, "ns", ("foodweb_ulanowicz", x)) for x in (
    "baydry baywet chesapeake ches_lower ches_middle ches_upper crystal_control crystal_delta "
    "cypdry cypwet everglades gramdry gramwet mangdry mangwet maspalomas michigan mondego "
    "narragansett rhode stmarks").split()] + [
    ("Food web", "littlerock", "ns", ("foodweb_little_rock", "foodweb_little_rock")),
    ("Neuronal", "C.elegans", "ns", ("celegansneural", "celegansneural")),
    ("Genetic regulatory", "TRN-Yeast", "ns", ("yeast_transcription", "yeast_transcription")),
    ("Genetic regulatory", "TRN-EC", "ns", ("ecoli_transcription", "v1.0")),
    ("Social communication", "Email-Enron", "snap", "email-Enron"),
    ("Social communication", "Email-EuAll", "snap", "email-EuAll"),
    ("Social communication", "WikiTalk", "snap", "wiki-Talk"),
    ("Social trust", "Epinions", "snap", "soc-Epinions1"),
    ("Social trust", "Slashdot-0811", "snap", "soc-Slashdot0811"),
    ("Social trust", "Slashdot-0902", "snap", "soc-Slashdot0902"),
    ("Social trust", "Twitter", "snap", "twitter_combined"),
    ("Social trust", "WikiVote", "snap", "wiki-Vote"),
    ("Social trust", "Youtube", "snap", "com-youtube.ungraph"),
]


def load(entry):
    """(n, src, dst) of the simple undirected version of a catalogue entry."""
    _, _, source, key = entry
    if source == "snap":
        u, v = read_snap(key)
    else:
        u, v, _ = read_ns(*key)
    n, s, d, _ = simplify(u, v)
    return n, s, d
