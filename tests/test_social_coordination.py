"""Tests for social coordination: formation, coordination, and dissolution."""


from cogniarch.agents.identity import PersonalityTraits
from cogniarch.awareness.types import AgentSummary
from cogniarch.memory.social import SocialMemory
from cogniarch.social.coalition import Coalition
from cogniarch.social.coordination import CoalitionCoordinator
from cogniarch.social.dissolution import DissolutionDetector
from cogniarch.social.formation import CoalitionFormation

# ============================================================================
# CoalitionCoordinator Tests
# ============================================================================


def test_coordinator_assigns_leader_role():
    """Leader gets 'leader' role automatically."""
    coordinator = CoalitionCoordinator()
    coalition = Coalition(
        id="c1",
        name="Test Coalition",
        leader_id="agent1",
        members={"agent1", "agent2"},
        shared_goal="hunt",
    )
    traits = {
        "agent1": PersonalityTraits(),
        "agent2": PersonalityTraits(),
    }

    roles = coordinator.assign_roles(coalition, traits)

    assert roles["agent1"] == "leader"
    assert coalition.roles["agent1"] == "leader"


def test_coordinator_assigns_role_based_on_aggression():
    """High aggression agents become enforcers."""
    coordinator = CoalitionCoordinator()
    coalition = Coalition(
        id="c1",
        name="Test Coalition",
        leader_id="agent1",
        members={"agent1", "agent2"},
        shared_goal="hunt",
    )
    traits = {
        "agent1": PersonalityTraits(),
        "agent2": PersonalityTraits(aggression=0.8),
    }

    roles = coordinator.assign_roles(coalition, traits)

    assert roles["agent2"] == "enforcer"


def test_coordinator_assigns_role_based_on_curiosity():
    """High curiosity agents become scouts."""
    coordinator = CoalitionCoordinator()
    coalition = Coalition(
        id="c1",
        name="Test Coalition",
        leader_id="agent1",
        members={"agent1", "agent2"},
        shared_goal="hunt",
    )
    traits = {
        "agent1": PersonalityTraits(),
        "agent2": PersonalityTraits(curiosity=0.75),
    }

    roles = coordinator.assign_roles(coalition, traits)

    assert roles["agent2"] == "scout"


def test_coordinator_assigns_role_based_on_resource_sharing():
    """High resource_sharing agents become gatherers."""
    coordinator = CoalitionCoordinator()
    coalition = Coalition(
        id="c1",
        name="Test Coalition",
        leader_id="agent1",
        members={"agent1", "agent2"},
        shared_goal="hunt",
    )
    traits = {
        "agent1": PersonalityTraits(),
        "agent2": PersonalityTraits(resource_sharing=0.85),
    }

    roles = coordinator.assign_roles(coalition, traits)

    assert roles["agent2"] == "gatherer"


def test_coordinator_assigns_role_based_on_cooperation():
    """High cooperation agents become diplomats."""
    coordinator = CoalitionCoordinator()
    coalition = Coalition(
        id="c1",
        name="Test Coalition",
        leader_id="agent1",
        members={"agent1", "agent2"},
        shared_goal="hunt",
    )
    traits = {
        "agent1": PersonalityTraits(),
        "agent2": PersonalityTraits(cooperation_tendency=0.9),
    }

    roles = coordinator.assign_roles(coalition, traits)

    assert roles["agent2"] == "diplomat"


def test_coordinator_assigns_default_member_role():
    """Agents without dominant traits become generic members."""
    coordinator = CoalitionCoordinator()
    coalition = Coalition(
        id="c1",
        name="Test Coalition",
        leader_id="agent1",
        members={"agent1", "agent2"},
        shared_goal="hunt",
    )
    traits = {
        "agent1": PersonalityTraits(),
        "agent2": PersonalityTraits(
            aggression=0.5, curiosity=0.5, resource_sharing=0.5, cooperation_tendency=0.5
        ),
    }

    roles = coordinator.assign_roles(coalition, traits)

    assert roles["agent2"] == "member"


def test_coordinator_assigns_member_role_when_traits_missing():
    """Agents without trait data become generic members."""
    coordinator = CoalitionCoordinator()
    coalition = Coalition(
        id="c1",
        name="Test Coalition",
        leader_id="agent1",
        members={"agent1", "agent2"},
        shared_goal="hunt",
    )
    traits = {
        "agent1": PersonalityTraits(),
        # agent2 has no trait data
    }

    roles = coordinator.assign_roles(coalition, traits)

    assert roles["agent2"] == "member"


def test_coordinator_assigns_roles_to_all_members():
    """All coalition members get role assignments."""
    coordinator = CoalitionCoordinator()
    coalition = Coalition(
        id="c1",
        name="Test Coalition",
        leader_id="agent1",
        members={"agent1", "agent2", "agent3", "agent4"},
        shared_goal="hunt",
    )
    traits = {
        "agent1": PersonalityTraits(),
        "agent2": PersonalityTraits(aggression=0.8),
        "agent3": PersonalityTraits(curiosity=0.75),
        "agent4": PersonalityTraits(resource_sharing=0.85),
    }

    roles = coordinator.assign_roles(coalition, traits)

    assert len(roles) == 4
    assert all(agent_id in roles for agent_id in coalition.members)


# ============================================================================
# CoalitionFormation Tests
# ============================================================================


def test_formation_high_sociability_can_propose():
    """High sociability agents can propose coalitions."""
    formation = CoalitionFormation(sociability_threshold=0.6)
    traits = PersonalityTraits(sociability=0.8, cooperation_tendency=0.7)
    visible = [
        AgentSummary(
            agent_id="agent2",
            position=(1, 1),
            apparent_health="healthy",
            is_carrying_items=False,
        )
    ]
    social_mem = SocialMemory()
    # Create trusted relationship
    rel = social_mem.get_or_create("agent2")
    rel.trust = 0.7
    needs = {"hunger": 100.0}

    should_propose = formation.should_propose(traits, visible, social_mem, needs)

    assert should_propose is True


def test_formation_low_sociability_cannot_propose():
    """Low sociability agents won't propose coalitions."""
    formation = CoalitionFormation(sociability_threshold=0.6)
    traits = PersonalityTraits(sociability=0.3, cooperation_tendency=0.7)
    visible = [
        AgentSummary(
            agent_id="agent2",
            position=(1, 1),
            apparent_health="healthy",
            is_carrying_items=False,
        )
    ]
    social_mem = SocialMemory()
    needs = {"hunger": 100.0}

    should_propose = formation.should_propose(traits, visible, social_mem, needs)

    assert should_propose is False


def test_formation_no_visible_agents_cannot_propose():
    """Can't propose coalition without visible agents."""
    formation = CoalitionFormation(sociability_threshold=0.6)
    traits = PersonalityTraits(sociability=0.8, cooperation_tendency=0.7)
    visible = []  # No one visible
    social_mem = SocialMemory()
    needs = {"hunger": 100.0}

    should_propose = formation.should_propose(traits, visible, social_mem, needs)

    assert should_propose is False


def test_formation_low_cooperation_cannot_propose():
    """Low cooperation agents won't propose coalitions."""
    formation = CoalitionFormation(sociability_threshold=0.6)
    traits = PersonalityTraits(sociability=0.8, cooperation_tendency=0.2)
    visible = [
        AgentSummary(
            agent_id="agent2",
            position=(1, 1),
            apparent_health="healthy",
            is_carrying_items=False,
        )
    ]
    social_mem = SocialMemory()
    needs = {"hunger": 100.0}

    should_propose = formation.should_propose(traits, visible, social_mem, needs)

    assert should_propose is False


def test_formation_no_trusted_agents_cannot_propose():
    """Won't propose without at least one trusted agent visible."""
    formation = CoalitionFormation(sociability_threshold=0.6)
    traits = PersonalityTraits(sociability=0.8, cooperation_tendency=0.7)
    visible = [
        AgentSummary(
            agent_id="agent2",
            position=(1, 1),
            apparent_health="healthy",
            is_carrying_items=False,
        )
    ]
    social_mem = SocialMemory()
    # Low trust relationship
    rel = social_mem.get_or_create("agent2")
    rel.trust = 0.3
    needs = {"hunger": 100.0}

    should_propose = formation.should_propose(traits, visible, social_mem, needs)

    assert should_propose is False


def test_formation_accept_high_trust_proposer():
    """Accept proposal from highly trusted agent."""
    formation = CoalitionFormation()
    traits = PersonalityTraits(cooperation_tendency=0.5)
    social_mem = SocialMemory()
    # High trust relationship
    rel = social_mem.get_or_create("proposer1")
    rel.trust = 0.8
    needs = {"hunger": 100.0}

    should_accept = formation.should_accept(traits, "proposer1", social_mem, "hunt", needs)

    assert should_accept is True


def test_formation_reject_if_attacked_by_proposer():
    """Never accept from an agent who attacked us."""
    formation = CoalitionFormation()
    traits = PersonalityTraits(cooperation_tendency=0.9)
    social_mem = SocialMemory()
    rel = social_mem.get_or_create("proposer1")
    rel.trust = 0.8  # Even high trust
    rel.was_attacked_by = True
    needs = {"hunger": 100.0}

    should_accept = formation.should_accept(traits, "proposer1", social_mem, "hunt", needs)

    assert should_accept is False


def test_formation_accept_unknown_agent_if_cooperative():
    """Cooperative agents accept from unknown agents."""
    formation = CoalitionFormation()
    traits = PersonalityTraits(cooperation_tendency=0.7)
    social_mem = SocialMemory()
    # No relationship exists
    needs = {"hunger": 100.0}

    should_accept = formation.should_accept(traits, "unknown_agent", social_mem, "hunt", needs)

    assert should_accept is True


def test_formation_reject_unknown_agent_if_uncooperative():
    """Uncooperative agents reject unknown agents."""
    formation = CoalitionFormation()
    traits = PersonalityTraits(cooperation_tendency=0.4)
    social_mem = SocialMemory()
    # No relationship exists
    needs = {"hunger": 100.0}

    should_accept = formation.should_accept(traits, "unknown_agent", social_mem, "hunt", needs)

    assert should_accept is False


def test_formation_accept_moderate_trust_if_cooperative():
    """Cooperative agents accept moderate trust proposals."""
    formation = CoalitionFormation()
    traits = PersonalityTraits(cooperation_tendency=0.7)
    social_mem = SocialMemory()
    rel = social_mem.get_or_create("proposer1")
    rel.trust = 0.6  # Moderate trust
    needs = {"hunger": 100.0}

    should_accept = formation.should_accept(traits, "proposer1", social_mem, "hunt", needs)

    assert should_accept is True


def test_formation_reject_low_trust_proposer():
    """Low trust proposals are rejected."""
    formation = CoalitionFormation()
    traits = PersonalityTraits(cooperation_tendency=0.5)
    social_mem = SocialMemory()
    rel = social_mem.get_or_create("proposer1")
    rel.trust = 0.2
    needs = {"hunger": 100.0}

    should_accept = formation.should_accept(traits, "proposer1", social_mem, "hunt", needs)

    assert should_accept is False


def test_formation_accept_hunt_goal_when_hungry():
    """Accept hunt coalition when hungry, even with moderate trust."""
    formation = CoalitionFormation()
    traits = PersonalityTraits(cooperation_tendency=0.4)
    social_mem = SocialMemory()
    rel = social_mem.get_or_create("proposer1")
    rel.trust = 0.5  # Moderate trust
    needs = {"hunger": 30.0}  # Very hungry

    should_accept = formation.should_accept(traits, "proposer1", social_mem, "hunt", needs)

    assert should_accept is True


def test_formation_accept_defend_goal_when_injured():
    """Accept defend coalition when injured, even with moderate trust."""
    formation = CoalitionFormation()
    traits = PersonalityTraits(cooperation_tendency=0.4)
    social_mem = SocialMemory()
    rel = social_mem.get_or_create("proposer1")
    rel.trust = 0.5  # Moderate trust
    needs = {"health": 50.0}  # Low health

    should_accept = formation.should_accept(traits, "proposer1", social_mem, "defend", needs)

    assert should_accept is True


# ============================================================================
# DissolutionDetector Tests
# ============================================================================


def test_dissolution_healthy_coalition_survives():
    """Healthy coalition is not dissolved."""
    detector = DissolutionDetector(min_cohesion=0.3, min_effectiveness=0.2)
    coalition = Coalition(
        id="c1",
        name="Test Coalition",
        leader_id="agent1",
        members={"agent1", "agent2", "agent3"},
        shared_goal="hunt",
        formation_tick=10,
        cohesion=0.7,
        effectiveness=0.6,
    )
    social_memories = {}
    tick = 50

    reason = detector.check(coalition, tick, social_memories)

    assert reason is None


def test_dissolution_low_cohesion_triggers():
    """Coalition dissolves when cohesion is too low."""
    detector = DissolutionDetector(min_cohesion=0.3, min_effectiveness=0.2)
    coalition = Coalition(
        id="c1",
        name="Test Coalition",
        leader_id="agent1",
        members={"agent1", "agent2", "agent3"},
        shared_goal="hunt",
        formation_tick=10,
        cohesion=0.2,  # Below threshold
        effectiveness=0.6,
    )
    social_memories = {}
    tick = 50

    reason = detector.check(coalition, tick, social_memories)

    assert reason == "low_cohesion"


def test_dissolution_insufficient_members():
    """Coalition dissolves when it has fewer than 2 members."""
    detector = DissolutionDetector(min_cohesion=0.3, min_effectiveness=0.2)
    coalition = Coalition(
        id="c1",
        name="Test Coalition",
        leader_id="agent1",
        members={"agent1"},  # Only 1 member
        shared_goal="hunt",
        formation_tick=10,
        cohesion=0.7,
        effectiveness=0.6,
    )
    social_memories = {}
    tick = 50

    reason = detector.check(coalition, tick, social_memories)

    assert reason == "insufficient_members"


def test_dissolution_expired_age():
    """Old coalitions expire naturally."""
    detector = DissolutionDetector(min_cohesion=0.3, min_effectiveness=0.2, max_age_ticks=500)
    coalition = Coalition(
        id="c1",
        name="Test Coalition",
        leader_id="agent1",
        members={"agent1", "agent2"},
        shared_goal="hunt",
        formation_tick=10,
        cohesion=0.7,
        effectiveness=0.6,
    )
    social_memories = {}
    tick = 600  # Age = 590 ticks

    reason = detector.check(coalition, tick, social_memories)

    assert reason == "expired"


def test_dissolution_ineffective_after_time():
    """Coalition dissolves if ineffective after initial period."""
    detector = DissolutionDetector(min_cohesion=0.3, min_effectiveness=0.2)
    coalition = Coalition(
        id="c1",
        name="Test Coalition",
        leader_id="agent1",
        members={"agent1", "agent2"},
        shared_goal="hunt",
        formation_tick=10,
        cohesion=0.7,
        effectiveness=0.1,  # Below threshold
    )
    social_memories = {}
    tick = 50  # Age = 40 ticks (> 20)

    reason = detector.check(coalition, tick, social_memories)

    assert reason == "ineffective"


def test_dissolution_ineffective_ignored_when_young():
    """Young coalitions are not dissolved for low effectiveness."""
    detector = DissolutionDetector(min_cohesion=0.3, min_effectiveness=0.2)
    coalition = Coalition(
        id="c1",
        name="Test Coalition",
        leader_id="agent1",
        members={"agent1", "agent2"},
        shared_goal="hunt",
        formation_tick=10,
        cohesion=0.7,
        effectiveness=0.1,  # Below threshold
    )
    social_memories = {}
    tick = 20  # Age = 10 ticks (< 20)

    reason = detector.check(coalition, tick, social_memories)

    assert reason is None  # Too young to judge effectiveness


def test_dissolution_trust_breakdown():
    """Coalition dissolves when trust between members breaks down."""
    detector = DissolutionDetector(min_cohesion=0.3, min_effectiveness=0.2, min_trust_threshold=0.3)
    coalition = Coalition(
        id="c1",
        name="Test Coalition",
        leader_id="agent1",
        members={"agent1", "agent2", "agent3"},  # 3 members for pairwise checks
        shared_goal="hunt",
        formation_tick=10,
        cohesion=0.7,
        effectiveness=0.6,
    )
    # Set up bidirectional low trust so ordering of set iteration doesn't matter
    social_mem1 = SocialMemory()
    social_mem1.get_or_create("agent2").trust = 0.1
    social_mem1.get_or_create("agent3").trust = 0.1
    social_mem2 = SocialMemory()
    social_mem2.get_or_create("agent1").trust = 0.1
    social_mem2.get_or_create("agent3").trust = 0.1
    social_mem3 = SocialMemory()
    social_mem3.get_or_create("agent1").trust = 0.1
    social_mem3.get_or_create("agent2").trust = 0.1
    social_memories = {
        "agent1": social_mem1,
        "agent2": social_mem2,
        "agent3": social_mem3,
    }
    tick = 50

    reason = detector.check(coalition, tick, social_memories)

    assert reason == "trust_breakdown"


def test_dissolution_internal_conflict():
    """Coalition dissolves when members attack each other."""
    detector = DissolutionDetector(min_cohesion=0.3, min_effectiveness=0.2)
    coalition = Coalition(
        id="c1",
        name="Test Coalition",
        leader_id="agent1",
        members={"agent1", "agent2", "agent3"},
        shared_goal="hunt",
        formation_tick=10,
        cohesion=0.7,
        effectiveness=0.6,
    )
    # Set up attack records from all members' perspectives so set ordering doesn't matter
    # agent1 was attacked by agent2
    social_mem1 = SocialMemory()
    rel1 = social_mem1.get_or_create("agent2")
    rel1.trust = 0.8
    rel1.was_attacked_by = True
    # agent2 also records the attack from its side
    social_mem2 = SocialMemory()
    rel2 = social_mem2.get_or_create("agent1")
    rel2.trust = 0.8
    rel2.was_attacked_by = True
    social_memories = {"agent1": social_mem1, "agent2": social_mem2}
    tick = 50

    reason = detector.check(coalition, tick, social_memories)

    assert reason == "internal_conflict"


def test_dissolution_high_trust_survives():
    """Coalition with high mutual trust survives."""
    detector = DissolutionDetector(min_cohesion=0.3, min_effectiveness=0.2, min_trust_threshold=0.3)
    coalition = Coalition(
        id="c1",
        name="Test Coalition",
        leader_id="agent1",
        members={"agent1", "agent2"},
        shared_goal="hunt",
        formation_tick=10,
        cohesion=0.7,
        effectiveness=0.6,
    )
    social_mem1 = SocialMemory()
    rel1 = social_mem1.get_or_create("agent2")
    rel1.trust = 0.8
    social_mem2 = SocialMemory()
    rel2 = social_mem2.get_or_create("agent1")
    rel2.trust = 0.7
    social_memories = {"agent1": social_mem1, "agent2": social_mem2}
    tick = 50

    reason = detector.check(coalition, tick, social_memories)

    assert reason is None


def test_dissolution_no_social_memory_survives():
    """Coalition without social memory data survives (can't evaluate trust)."""
    detector = DissolutionDetector(min_cohesion=0.3, min_effectiveness=0.2)
    coalition = Coalition(
        id="c1",
        name="Test Coalition",
        leader_id="agent1",
        members={"agent1", "agent2"},
        shared_goal="hunt",
        formation_tick=10,
        cohesion=0.7,
        effectiveness=0.6,
    )
    social_memories = {}  # No social memory
    tick = 50

    reason = detector.check(coalition, tick, social_memories)

    assert reason is None
