"""A permission slip names its actions from Prism's list (`prism.trust.ledger.ACTIONS`, which
`prism.trust.slip` checks), and a grant from Mantle's (`mantle.attenuation.ACTIONS`): Mantle's base
install holds no Prism, so the lists are two. They are one vocabulary, in one order, so an action a
slip permits is an action a grant carries."""
from mantle.attenuation import ACTIONS as GRANT_ACTIONS
from prism.trust.ledger import ACTIONS as SLIP_ACTIONS


def test_a_slip_and_a_grant_name_the_same_actions_in_the_same_order():
    assert tuple(SLIP_ACTIONS) == tuple(GRANT_ACTIONS)
