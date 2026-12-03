import unittest
import numpy as np

from edl_advanced.env import load_config
from edl_advanced.reward import compute, potentials


def state(x=.30, held=False, lifted=False, placed=False):
    return dict(eef_xyz=np.array([.27,0,.02]), cube_xyz=np.array([x,0,.008]),
                cube_rotation=np.eye(3), gripper_yaw_rad=0., both_jaws_loaded=held,
                clearance_m=.03 if held else 0., lifted_history=lifted,
                placement_candidate=placed, ik_rejected=False, unsafe_collision=False)


class RewardTests(unittest.TestCase):
    def compute(self, before, after, variant='improved', terminal=False, success=False, failure=False):
        return compute(before, after, np.zeros(6), variant=variant, gamma=.99,
                       config=load_config()['reward'], terminated=terminal, success=success, failure=failure)

    def test_variants_share_all_common_terms(self):
        a,b=state(),state(.35,True,True)
        _,baseline=self.compute(a,b,'baseline')
        _,improved=self.compute(a,b,'improved')
        for key in baseline:
            if key!='stage_potential':self.assertEqual(baseline[key],improved[key])

    def test_total_matches_logged_components(self):
        total,terms=self.compute(state(),state(.35,True,True))
        self.assertAlmostEqual(total,sum(terms.values()))

    def test_potential_telescopes_including_terminal(self):
        states=[state(),state(.32,True,True),state(.39,False,True,True)]
        discounted=0.
        for i in range(2):
            _,terms=self.compute(states[i],states[i+1],terminal=i==1,success=i==1)
            discounted+=(.99**i)*(terms['distance_potential']+terms['stage_potential'])
        self.assertAlmostEqual(discounted,-sum(potentials(states[0])))

    def test_external_truncation_does_not_zero_next_potential(self):
        a,b=state(),state(.32)
        _,terms=self.compute(a,b,terminal=False)
        self.assertAlmostEqual(terms['distance_potential'],.99*potentials(b)[0]-potentials(a)[0])

    def test_failure_remains_negative(self):
        total,_=self.compute(state(),state(),terminal=True,failure=True)
        self.assertLess(total,0.)


if __name__=='__main__':unittest.main()
