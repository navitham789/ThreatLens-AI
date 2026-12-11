
from scapy.all import IP, TCP
from cicflowmeter.flow import Flow
from cicflowmeter.features.context import PacketDirection

from network_capture.feature_mapper import map_flow_features


# Create sample forward TCP packet
packet = IP(
    src="10.0.0.1",
    dst="10.0.0.2"
) / TCP(
    sport=12345,
    dport=80,
    flags="C"
)

# Extract CICFlowMeter flow
flow = Flow(packet, PacketDirection.FORWARD)

# Extract raw CICFlowMeter features
raw_features = flow.get_data()

# Calculate actual CWR count from stored packets
cwr_flag_count = sum(
    1
    for stored_packet, direction in flow.packets
    if TCP in stored_packet
    and bool(int(stored_packet[TCP].flags) & 0x80)
)

# Convert to model-compatible features
mapped_features = map_flow_features(
    raw_features,
    cwr_flag_count
)

print("\nTHREATLENS AI FEATURE MAPPING TEST")
print("=" * 45)

print("Raw CICFlowMeter features:", len(raw_features))
print("Mapped model features:", mapped_features.shape[1])
print("CWR Flag Count:", cwr_flag_count)

print("\nMapped feature sample:")
print(mapped_features.iloc[0].head(10))

print("\nFinal shape:", mapped_features.shape)
print("All values finite:", mapped_features.notna().all().all())

print("\nFEATURE MAPPING TEST COMPLETED!")
