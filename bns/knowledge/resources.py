"""Hospital resource tiers.

The four tier names (Basic, Limited, Enhanced, Maximal) come from the Breast Health
Global Initiative framework that ASCO's resource-stratified guidelines use
(ASCO_RS_MBC_2024). WHICH capabilities each tier has is our own illustrative mapping:
ASCO's tier definitions sit in an image table we could not read, so this is labelled
an assumption on the website.
"""

TIER_WEIGHTS = {"maximal": 40.0, "enhanced": 30.0, "limited": 20.0, "basic": 10.0}

CAPABILITIES = {
    #             PET-CT  NGS    RT     IO     pertuzumab trastuzumab CDK4/6 PARP  thoracic surgery
    "maximal":  dict(pet_ct=True,  ngs=True,  radiotherapy=True,  immunotherapy=True,
                     pertuzumab=True,  trastuzumab=True,  cdk46=True,  parp=True,  thoracic_surgery=True),
    "enhanced": dict(pet_ct=True,  ngs=True,  radiotherapy=True,  immunotherapy=True,
                     pertuzumab=True,  trastuzumab=True,  cdk46=True,  parp=True,  thoracic_surgery=True),
    "limited":  dict(pet_ct=False, ngs=False, radiotherapy=True,  immunotherapy=False,
                     pertuzumab=False, trastuzumab=True,  cdk46=False, parp=False, thoracic_surgery=True),
    "basic":    dict(pet_ct=False, ngs=False, radiotherapy=False, immunotherapy=False,
                     pertuzumab=False, trastuzumab=False, cdk46=False, parp=False, thoracic_surgery=False),
}

CAPABILITY_LABELS = {
    "pet_ct": "PET-CT",
    "ngs": "NGS panel testing",
    "radiotherapy": "radiotherapy unit",
    "immunotherapy": "immune checkpoint inhibitors",
    "pertuzumab": "pertuzumab",
    "trastuzumab": "trastuzumab",
    "cdk46": "CDK4/6 inhibitors",
    "parp": "PARP inhibitors",
    "thoracic_surgery": "thoracic surgery service",
}

TIER_SOURCE = "ASCO_RS_MBC_2024"
MAPPING_SOURCE = "ASSUMPTION"
