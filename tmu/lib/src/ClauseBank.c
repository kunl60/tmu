/*

Copyright (c) 2022 Ole-Christoffer Granmo

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

This code implements the Convolutional Tsetlin Machine from paper arXiv:1905.09688
https://arxiv.org/abs/1905.09688

*/

#ifdef _MSC_VER
#  include <intrin.h>
#  define __builtin_popcount __popcnt
#endif

#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include <math.h>
#include <string.h>
#include "fast_rand.h"

#include "ClauseBank.h"

static inline void cb_initialize_random_streams(unsigned int *feedback_to_ta, int number_of_literals, int number_of_ta_chunks, float s)
{
	// Initialize all bits to zero	
	memset(feedback_to_ta, 0, number_of_ta_chunks*sizeof(unsigned int));

	int n = number_of_literals;
	float p = 1.0 / s;

	int active = normal(n * p, n * p * (1 - p));
	active = active >= n ? n : active;
	active = active < 0 ? 0 : active;
	while (active--) {
		int f = fast_rand() % (number_of_literals);
		while (feedback_to_ta[f / 32] & (1 << (f % 32))) {
			f = fast_rand() % (number_of_literals);
	    }
		feedback_to_ta[f / 32] |= 1 << (f % 32);
	}
}

// Increment the states of each of those 32 Tsetlin Automata flagged in the active bit vector.
static inline void cb_inc(unsigned int *ta_state, unsigned int active, int number_of_state_bits)
{
	unsigned int carry, carry_next;

	carry = active;
	for (int b = 0; b < number_of_state_bits; ++b) {

		carry_next = ta_state[b] & carry; // Sets carry bits (overflow) passing on to next bit
		ta_state[b] = ta_state[b] ^ carry; // Performs increments with XOR
		carry = carry_next;
	}

	if (carry > 0) {
		for (int b = 0; b < number_of_state_bits; ++b) {
			ta_state[b] |= carry;
		}
	} 	
}

// Decrement the states of each of those 32 Tsetlin Automata flagged in the active bit vector.
static inline void cb_dec(
        unsigned int *ta_state,
        unsigned int active,
        int number_of_state_bits
){
	unsigned int carry, carry_next;
    unsigned int ta_val;

	carry = active;
	for (int b = 0; b < number_of_state_bits; ++b) {

        ta_val = ta_state[b];
        carry_next = (~ta_val) & carry; // Sets carry bits (overflow) passing on to next bit
        ta_state[b] = ta_val ^ carry; // Performs increments with XOR
        carry = carry_next;

	}

	if (carry > 0) {
		for (int b = 0; b < number_of_state_bits; ++b) {
			ta_state[b] &= ~carry;
		}
	}
}

/* Calculate the output of each clause using the actions of each Tsetline Automaton. */
static inline void cb_calculate_clause_output_feedback(unsigned int *ta_state, unsigned int *output_one_patches, unsigned int *clause_output, unsigned int *clause_patch, int number_of_ta_chunks, int number_of_state_bits, unsigned int filter, int number_of_patches, unsigned int *literal_active, unsigned int *Xi)
{
	int output_one_patches_count = 0;
	for (int patch = 0; patch < number_of_patches; ++patch) {
		unsigned int output = 1;
		for (int k = 0; k < number_of_ta_chunks-1; k++) {
			unsigned int pos = k*number_of_state_bits + number_of_state_bits-1;
			output = output && (ta_state[pos] & (Xi[patch*number_of_ta_chunks + k] | (~literal_active[k]))) == ta_state[pos];

			if (!output) {
				break;
			}
		}

		unsigned int pos = (number_of_ta_chunks-1)*number_of_state_bits + number_of_state_bits-1;
		output = output &&
			(ta_state[pos] & (Xi[patch*number_of_ta_chunks + number_of_ta_chunks - 1] | (~literal_active[number_of_ta_chunks - 1])) & filter) ==
			(ta_state[pos] & filter);

		if (output) {
			output_one_patches[output_one_patches_count] = patch;
			output_one_patches_count++;
		}
	}

	if (output_one_patches_count > 0) {
		*clause_output = 1;

		int patch_id = fast_rand() % output_one_patches_count;
 		*clause_patch = output_one_patches[patch_id];
	} else {
		*clause_output = 0;
	}
}

/* Calculate the output of each clause using the actions of each Tsetline Automaton. */
static inline int cb_calculate_clause_output_single_false_literal(unsigned int *ta_state, unsigned int *candidate_offending_literals, int number_of_ta_chunks, int number_of_state_bits, unsigned int filter, int number_of_patches, unsigned int *literal_active, unsigned int *Xi)
{
	int offending_literals_count = 0;
	int offending_literal_id = 0;
	for (int patch = 0; patch < number_of_patches; ++patch) {
		unsigned int max_one_offending_literal = 1;
		unsigned int already_one_offending_literal = 0;

		for (int k = 0; k < number_of_ta_chunks-1; k++) {
			unsigned int pos = k*number_of_state_bits + number_of_state_bits-1;
			unsigned int offending_literals = (ta_state[pos] & (Xi[patch*number_of_ta_chunks + k] | (~literal_active[k]))) ^ ta_state[pos];
			if ((offending_literals & (offending_literals - 1)) > 0) {
				max_one_offending_literal = 0;
				break;
			} else if (offending_literals != 0) {
				if (!already_one_offending_literal) {
					already_one_offending_literal = 1;
					offending_literal_id = log2(offending_literals);
				} else {
					max_one_offending_literal = 0;
					break;
				}
			}
		}

		unsigned int pos = (number_of_ta_chunks-1)*number_of_state_bits + number_of_state_bits-1;
		unsigned int offending_literals = (ta_state[pos] & (Xi[patch*number_of_ta_chunks + number_of_ta_chunks - 1] | (~literal_active[number_of_ta_chunks - 1])) & filter) ^ (ta_state[pos] & filter);
		if ((offending_literals & (offending_literals - 1)) > 0) {
			max_one_offending_literal = 0;
			break;
		} else if (offending_literals != 0) {
			if (!already_one_offending_literal) {
				already_one_offending_literal = 1;
				offending_literal_id = log2(offending_literals);
			} else {
				max_one_offending_literal = 0;
				break;
			}
		}

		if (max_one_offending_literal && already_one_offending_literal) {
			candidate_offending_literals[offending_literals_count] = offending_literal_id;
			offending_literals_count++;
		}
	}

	if (offending_literals_count > 0) {
		int offending_literal_pos = fast_rand() % offending_literals_count;
 		return(candidate_offending_literals[offending_literal_pos]);
	} else {
		return(-1);
	}
}

static inline unsigned int cb_calculate_clause_output_update(unsigned int *ta_state, int number_of_ta_chunks, int number_of_state_bits, unsigned int filter, int number_of_patches, unsigned int *literal_active, unsigned int *Xi)
{
	for (int patch = 0; patch < number_of_patches; ++patch) {
		unsigned int output = 1;
		for (int k = 0; k < number_of_ta_chunks-1; k++) {
			unsigned int pos = k*number_of_state_bits + number_of_state_bits-1;
			output = output && (ta_state[pos] & (Xi[patch*number_of_ta_chunks + k] | (~literal_active[k]))) == ta_state[pos];

			if (!output) {
				break;
			}
		}

		unsigned int pos = (number_of_ta_chunks-1)*number_of_state_bits + number_of_state_bits-1;
		output = output &&
			(ta_state[pos] & (Xi[patch*number_of_ta_chunks + number_of_ta_chunks - 1] | (~literal_active[number_of_ta_chunks - 1])) & filter) ==
			(ta_state[pos] & filter);

		if (output) {
			return(1);
		}
	}

	return(0);
}

static inline void cb_calculate_clause_output_patchwise(unsigned int *ta_state, int number_of_ta_chunks, int number_of_state_bits, unsigned int filter, int number_of_patches, unsigned int *output, unsigned int *Xi)
{
	for (int patch = 0; patch < number_of_patches; ++patch) {
		output[patch] = 1;
		for (int k = 0; k < number_of_ta_chunks-1; k++) {
			unsigned int pos = k*number_of_state_bits + number_of_state_bits-1;
			output[patch] = output[patch] && (ta_state[pos] & Xi[patch*number_of_ta_chunks + k]) == ta_state[pos];

			if (!output[patch]) {
				break;
			}
		}

		unsigned int pos = (number_of_ta_chunks-1)*number_of_state_bits + number_of_state_bits-1;
		output[patch] = output[patch] &&
			(ta_state[pos] & Xi[patch*number_of_ta_chunks + number_of_ta_chunks - 1] & filter) ==
			(ta_state[pos] & filter);
	}

	return;
}

static inline unsigned int cb_calculate_clause_output_predict(unsigned int *ta_state, int number_of_ta_chunks, int number_of_state_bits, unsigned int filter, int number_of_patches, unsigned int *Xi)
{
	for (int patch = 0; patch < number_of_patches; ++patch) {
		unsigned int output = 1;
		unsigned int all_exclude = 1;
		for (int k = 0; k < number_of_ta_chunks-1; k++) {
			unsigned int pos = k*number_of_state_bits + number_of_state_bits-1;
			output = output && (ta_state[pos] & Xi[patch*number_of_ta_chunks + k]) == ta_state[pos];

			if (!output) {
				break;
			}
			all_exclude = all_exclude && (ta_state[pos] == 0);
		}

		unsigned int pos = (number_of_ta_chunks-1)*number_of_state_bits + number_of_state_bits-1;
		output = output &&
			(ta_state[pos] & Xi[patch*number_of_ta_chunks + number_of_ta_chunks - 1] & filter) ==
			(ta_state[pos] & filter);

		all_exclude = all_exclude && ((ta_state[pos] & filter) == 0);

		if (output && all_exclude == 0) {
			return(1);
		}
	}

	return(0);
}


void cb_type_i_feedback(
        unsigned int *ta_state,
        unsigned int *feedback_to_ta,
        unsigned int *output_one_patches,
        int number_of_clauses,
        int number_of_literals,
        int number_of_state_bits,
        int number_of_patches,
        float update_p,
        float s,
        unsigned int boost_true_positive_feedback,
        unsigned int reuse_random_feedback,
        unsigned int max_included_literals,
        unsigned int *clause_active,
        unsigned int *literal_active,
        unsigned int *Xi
)
{
    // Lage mask/filter
	unsigned int filter;
	if (((number_of_literals) % 32) != 0) {
		filter  = (~(0xffffffff << ((number_of_literals) % 32)));
	} else {
		filter = 0xffffffff;
	}
	unsigned int number_of_ta_chunks = (number_of_literals-1)/32 + 1;

	if (reuse_random_feedback && s > 1.0) {
		cb_initialize_random_streams(feedback_to_ta, number_of_literals, number_of_ta_chunks, s);
	}

	for (int j = 0; j < number_of_clauses; ++j) {
		if ((((float)fast_rand())/((float)FAST_RAND_MAX) > update_p) || (!clause_active[j])) {
			continue;
		}

		unsigned int clause_pos = j*number_of_ta_chunks*number_of_state_bits;

		unsigned int clause_output;
		unsigned int clause_patch;

		cb_calculate_clause_output_feedback(&ta_state[clause_pos], output_one_patches, &clause_output, &clause_patch, number_of_ta_chunks, number_of_state_bits, filter, number_of_patches, literal_active, Xi);

		if (!reuse_random_feedback && s > 1.0) {
			cb_initialize_random_streams(feedback_to_ta, number_of_literals, number_of_ta_chunks, s);
		}

		if (clause_output && cb_number_of_include_actions(ta_state, j, number_of_literals, number_of_state_bits) <= max_included_literals) {
			// Type Ia Feedback
			for (int k = 0; k < number_of_ta_chunks; ++k) {
				unsigned int ta_pos = k*number_of_state_bits;

				if (boost_true_positive_feedback == 1) {
	 				cb_inc(&ta_state[clause_pos + ta_pos], literal_active[k] & Xi[clause_patch*number_of_ta_chunks + k], number_of_state_bits);
				} else {
					cb_inc(&ta_state[clause_pos + ta_pos], literal_active[k] & Xi[clause_patch*number_of_ta_chunks + k] & (~feedback_to_ta[k]), number_of_state_bits);
				}

				if (s > 1.0) {
		 			cb_dec(&ta_state[clause_pos + ta_pos], literal_active[k] & (~Xi[clause_patch*number_of_ta_chunks + k]) & feedback_to_ta[k], number_of_state_bits);
		 		} else {
		 			cb_dec(&ta_state[clause_pos + ta_pos], literal_active[k] & (~Xi[clause_patch*number_of_ta_chunks + k]), number_of_state_bits);
		 		}
			}
		} else {
			// Type Ib Feedback
				
			for (int k = 0; k < number_of_ta_chunks; ++k) {
				unsigned int ta_pos = k*number_of_state_bits;

				if (s > 1.0) {
					cb_dec(&ta_state[clause_pos + ta_pos], literal_active[k] & feedback_to_ta[k], number_of_state_bits);
				} else {
					cb_dec(&ta_state[clause_pos + ta_pos], literal_active[k], number_of_state_bits);
				}
			}
		}
	}
}

/* Cycle pressure, for structure learning with one TM per variable (as YTM-1 guided/cycle.c).
 * push[k]: bit l set with probability cycle_p[k*32 + l], drawn fresh for every clause. */
static void cb_draw_push_mask(unsigned int *push, float *cycle_p, int number_of_literals, unsigned int number_of_ta_chunks)
{
	for (unsigned int k = 0; k < number_of_ta_chunks; ++k) {
		unsigned int mask = 0;
		for (int b = 0; b < 32; ++b) {
			int l = k*32 + b;
			if (l >= number_of_literals) {
				break;
			}
			float p = cycle_p[l];
			if (p > 0.0f && ((float)fast_rand())/((float)FAST_RAND_MAX) < p) {
				mask |= (1u << b);
			}
		}
		push[k] = mask;
	}
}

/* Type I feedback with cycle pressure: when a clause gets Type Ia, each literal l that is 1 (and so would be
 * reinforced) is left where it is instead with probability cycle_p[l]: no increment, and no decrement either. Only
 * Type Ib, when the clause does not fire, takes a pushed literal out.
 * Everything else is as cb_type_i_feedback; with cycle_p all zero it is cb_type_i_feedback. */
void cb_type_i_feedback_cycle(
        unsigned int *ta_state,
        unsigned int *feedback_to_ta,
        unsigned int *output_one_patches,
        int number_of_clauses,
        int number_of_literals,
        int number_of_state_bits,
        int number_of_patches,
        float update_p,
        float s,
        unsigned int boost_true_positive_feedback,
        unsigned int reuse_random_feedback,
        unsigned int max_included_literals,
        unsigned int *clause_active,
        unsigned int *literal_active,
        unsigned int *Xi,
        float *cycle_p
)
{
	unsigned int filter;
	if (((number_of_literals) % 32) != 0) {
		filter  = (~(0xffffffff << ((number_of_literals) % 32)));
	} else {
		filter = 0xffffffff;
	}
	unsigned int number_of_ta_chunks = (number_of_literals-1)/32 + 1;
	unsigned int push[number_of_ta_chunks];

	if (reuse_random_feedback && s > 1.0) {
		cb_initialize_random_streams(feedback_to_ta, number_of_literals, number_of_ta_chunks, s);
	}

	for (int j = 0; j < number_of_clauses; ++j) {
		if ((((float)fast_rand())/((float)FAST_RAND_MAX) > update_p) || (!clause_active[j])) {
			continue;
		}

		unsigned int clause_pos = j*number_of_ta_chunks*number_of_state_bits;

		unsigned int clause_output;
		unsigned int clause_patch;

		cb_calculate_clause_output_feedback(&ta_state[clause_pos], output_one_patches, &clause_output, &clause_patch, number_of_ta_chunks, number_of_state_bits, filter, number_of_patches, literal_active, Xi);

		if (!reuse_random_feedback && s > 1.0) {
			cb_initialize_random_streams(feedback_to_ta, number_of_literals, number_of_ta_chunks, s);
		}

		if (clause_output && cb_number_of_include_actions(ta_state, j, number_of_literals, number_of_state_bits) <= max_included_literals) {
			// Type Ia Feedback, with pushed literals that are 1 left where they are
			cb_draw_push_mask(push, cycle_p, number_of_literals, number_of_ta_chunks);
			for (int k = 0; k < number_of_ta_chunks; ++k) {
				unsigned int ta_pos = k*number_of_state_bits;
				unsigned int x = Xi[clause_patch*number_of_ta_chunks + k];

				if (boost_true_positive_feedback == 1) {
					cb_inc(&ta_state[clause_pos + ta_pos], literal_active[k] & x & (~push[k]), number_of_state_bits);
				} else {
					cb_inc(&ta_state[clause_pos + ta_pos], literal_active[k] & x & (~push[k]) & (~feedback_to_ta[k]), number_of_state_bits);
				}

				if (s > 1.0) {
					cb_dec(&ta_state[clause_pos + ta_pos], literal_active[k] & (~x) & feedback_to_ta[k], number_of_state_bits);
				} else {
					cb_dec(&ta_state[clause_pos + ta_pos], literal_active[k] & (~x), number_of_state_bits);
				}
			}
		} else {
			// Type Ib Feedback
			for (int k = 0; k < number_of_ta_chunks; ++k) {
				unsigned int ta_pos = k*number_of_state_bits;

				if (s > 1.0) {
					cb_dec(&ta_state[clause_pos + ta_pos], literal_active[k] & feedback_to_ta[k], number_of_state_bits);
				} else {
					cb_dec(&ta_state[clause_pos + ta_pos], literal_active[k], number_of_state_bits);
				}
			}
		}
	}
}

/* Type II feedback with cycle pressure: the include increment of literal l is skipped with probability
 * cycle_p[l], so Type II cannot pull a pushed variable back in. With cycle_p all zero it is cb_type_ii_feedback. */
void cb_type_ii_feedback_cycle(
        unsigned int *ta_state,
        unsigned int *output_one_patches,
        int number_of_clauses,
        int number_of_literals,
        int number_of_state_bits,
        int number_of_patches,
        float update_p,
        unsigned int *clause_active,
        unsigned int *literal_active,
        unsigned int *Xi,
        float *cycle_p
)
{
	unsigned int filter;
	if (((number_of_literals) % 32) != 0) {
		filter  = (~(0xffffffff << ((number_of_literals) % 32)));
	} else {
		filter = 0xffffffff;
	}
	unsigned int number_of_ta_chunks = (number_of_literals-1)/32 + 1;
	unsigned int push[number_of_ta_chunks];

	for (int j = 0; j < number_of_clauses; j++) {
		if ((((float)fast_rand())/((float)FAST_RAND_MAX) > update_p) || (!clause_active[j])) {
			continue;
		}

		unsigned int clause_pos = j*number_of_ta_chunks*number_of_state_bits;

		unsigned int clause_output;
		unsigned int clause_patch;
		cb_calculate_clause_output_feedback(&ta_state[clause_pos], output_one_patches, &clause_output, &clause_patch, number_of_ta_chunks, number_of_state_bits, filter, number_of_patches, literal_active, Xi);

		if (clause_output) {
			cb_draw_push_mask(push, cycle_p, number_of_literals, number_of_ta_chunks);
			for (int k = 0; k < number_of_ta_chunks; ++k) {
				unsigned int ta_pos = k*number_of_state_bits;
				cb_inc(&ta_state[clause_pos + ta_pos], literal_active[k] & (~Xi[clause_patch*number_of_ta_chunks + k]) & (~push[k]), number_of_state_bits);
			}
		}
	}
}

/* Group penalty (variable selection inside the clause feedback).
 *
 * variable_masks: (number_of_variables, number_of_ta_chunks), the literals of each variable as a bit mask
 * group_p:        (number_of_literals), the penalty of each literal's variable
 *
 * push[k]: bit l set with probability group_p[l] / max(1, n), n the number of literals of l's variable that this
 * clause includes. A variable keeps paying group_p for as long as the clause uses it, as group lasso keeps pressing on
 * a group while it is non-zero, but the cost is shared by its included literals: entering a clause costs a variable
 * the full penalty, using more of its literals spreads it. */
static void cb_draw_group_push_mask(
        unsigned int *push,
        unsigned int *clause_ta_state,
        unsigned int *variable_masks,
        int number_of_variables,
        float *group_p,
        int number_of_literals,
        unsigned int number_of_ta_chunks,
        int number_of_state_bits
)
{
	for (unsigned int k = 0; k < number_of_ta_chunks; ++k) {
		push[k] = 0;
	}

	for (int v = 0; v < number_of_variables; ++v) {
		unsigned int *mask = &variable_masks[v*number_of_ta_chunks];
		int included = 0;
		for (unsigned int k = 0; k < number_of_ta_chunks; ++k) {
			included += __builtin_popcount(mask[k] & clause_ta_state[k*number_of_state_bits + number_of_state_bits - 1]);
		}
		float share = included > 1 ? 1.0f / included : 1.0f;

		for (unsigned int k = 0; k < number_of_ta_chunks; ++k) {
			unsigned int candidates = mask[k];
			while (candidates) {
				int b = __builtin_ctz(candidates);
				candidates &= candidates - 1;
				int l = k*32 + b;
				if (l >= number_of_literals) {
					break;
				}
				float p = group_p[l] * share;
				if (p > 0.0f && ((float)fast_rand())/((float)FAST_RAND_MAX) < p) {
					push[k] |= (1u << b);
				}
			}
		}
	}
}

/* Type I feedback with a group penalty: when a clause gets Type Ia, a literal that is 1 (and so would be reinforced)
 * whose variable the clause does not use yet gets Type Ib instead with probability group_p[l]. Everything else is as
 * cb_type_i_feedback; with group_p all zero it is cb_type_i_feedback. */
void cb_type_i_feedback_group(
        unsigned int *ta_state,
        unsigned int *feedback_to_ta,
        unsigned int *output_one_patches,
        int number_of_clauses,
        int number_of_literals,
        int number_of_state_bits,
        int number_of_patches,
        float update_p,
        float s,
        unsigned int boost_true_positive_feedback,
        unsigned int reuse_random_feedback,
        unsigned int max_included_literals,
        unsigned int *clause_active,
        unsigned int *literal_active,
        unsigned int *Xi,
        unsigned int *variable_masks,
        int number_of_variables,
        float *group_p
)
{
	unsigned int filter;
	if (((number_of_literals) % 32) != 0) {
		filter  = (~(0xffffffff << ((number_of_literals) % 32)));
	} else {
		filter = 0xffffffff;
	}
	unsigned int number_of_ta_chunks = (number_of_literals-1)/32 + 1;
	unsigned int push[number_of_ta_chunks];

	if (reuse_random_feedback && s > 1.0) {
		cb_initialize_random_streams(feedback_to_ta, number_of_literals, number_of_ta_chunks, s);
	}

	for (int j = 0; j < number_of_clauses; ++j) {
		if ((((float)fast_rand())/((float)FAST_RAND_MAX) > update_p) || (!clause_active[j])) {
			continue;
		}

		unsigned int clause_pos = j*number_of_ta_chunks*number_of_state_bits;

		unsigned int clause_output;
		unsigned int clause_patch;

		cb_calculate_clause_output_feedback(&ta_state[clause_pos], output_one_patches, &clause_output, &clause_patch, number_of_ta_chunks, number_of_state_bits, filter, number_of_patches, literal_active, Xi);

		if (!reuse_random_feedback && s > 1.0) {
			cb_initialize_random_streams(feedback_to_ta, number_of_literals, number_of_ta_chunks, s);
		}

		if (clause_output && cb_number_of_include_actions(ta_state, j, number_of_literals, number_of_state_bits) <= max_included_literals) {
			// Type Ia Feedback, with literals of variables new to the clause turned into Type Ib
			cb_draw_group_push_mask(push, &ta_state[clause_pos], variable_masks, number_of_variables, group_p, number_of_literals, number_of_ta_chunks, number_of_state_bits);
			for (int k = 0; k < number_of_ta_chunks; ++k) {
				unsigned int ta_pos = k*number_of_state_bits;
				unsigned int x = Xi[clause_patch*number_of_ta_chunks + k];

				if (boost_true_positive_feedback == 1) {
					cb_inc(&ta_state[clause_pos + ta_pos], literal_active[k] & x & (~push[k]), number_of_state_bits);
				} else {
					cb_inc(&ta_state[clause_pos + ta_pos], literal_active[k] & x & (~push[k]) & (~feedback_to_ta[k]), number_of_state_bits);
				}

				if (s > 1.0) {
					cb_dec(&ta_state[clause_pos + ta_pos], literal_active[k] & ((~x) | push[k]) & feedback_to_ta[k], number_of_state_bits);
				} else {
					cb_dec(&ta_state[clause_pos + ta_pos], literal_active[k] & ((~x) | push[k]), number_of_state_bits);
				}
			}
		} else {
			// Type Ib Feedback
			for (int k = 0; k < number_of_ta_chunks; ++k) {
				unsigned int ta_pos = k*number_of_state_bits;

				if (s > 1.0) {
					cb_dec(&ta_state[clause_pos + ta_pos], literal_active[k] & feedback_to_ta[k], number_of_state_bits);
				} else {
					cb_dec(&ta_state[clause_pos + ta_pos], literal_active[k], number_of_state_bits);
				}
			}
		}
	}
}

/* Type II feedback with a group penalty: the include increment of a literal whose variable the clause does not use
 * yet is skipped with probability group_p[l]. With group_p all zero it is cb_type_ii_feedback. */
void cb_type_ii_feedback_group(
        unsigned int *ta_state,
        unsigned int *output_one_patches,
        int number_of_clauses,
        int number_of_literals,
        int number_of_state_bits,
        int number_of_patches,
        float update_p,
        unsigned int *clause_active,
        unsigned int *literal_active,
        unsigned int *Xi,
        unsigned int *variable_masks,
        int number_of_variables,
        float *group_p
)
{
	unsigned int filter;
	if (((number_of_literals) % 32) != 0) {
		filter  = (~(0xffffffff << ((number_of_literals) % 32)));
	} else {
		filter = 0xffffffff;
	}
	unsigned int number_of_ta_chunks = (number_of_literals-1)/32 + 1;
	unsigned int push[number_of_ta_chunks];

	for (int j = 0; j < number_of_clauses; j++) {
		if ((((float)fast_rand())/((float)FAST_RAND_MAX) > update_p) || (!clause_active[j])) {
			continue;
		}

		unsigned int clause_pos = j*number_of_ta_chunks*number_of_state_bits;

		unsigned int clause_output;
		unsigned int clause_patch;
		cb_calculate_clause_output_feedback(&ta_state[clause_pos], output_one_patches, &clause_output, &clause_patch, number_of_ta_chunks, number_of_state_bits, filter, number_of_patches, literal_active, Xi);

		if (clause_output) {
			cb_draw_group_push_mask(push, &ta_state[clause_pos], variable_masks, number_of_variables, group_p, number_of_literals, number_of_ta_chunks, number_of_state_bits);
			for (int k = 0; k < number_of_ta_chunks; ++k) {
				unsigned int ta_pos = k*number_of_state_bits;
				cb_inc(&ta_state[clause_pos + ta_pos], literal_active[k] & (~Xi[clause_patch*number_of_ta_chunks + k]) & (~push[k]), number_of_state_bits);
			}
		}
	}
}

/* Online drop probabilities, for structure learning with one TM per variable: on every training sample, how much
 * the error would rise if each variable's literals were left out of every clause, with the clauses and weights as
 * they are, and one step on that variable's drop probability. Called once per training sample, with the same
 * literal_active, clause_active and Xi as the TM's own update; it reads the clauses and weights and changes only
 * drop_p, gain_sum, gain_count and base_sq_error.
 *
 * clause_weights:      (clauses) the TM's weights, signed with bipolar clauses
 * variable_of_literal: (literals) the variable of each literal, -1 for none
 * variable_dropped:    NULL, or (variables) 0/1: the variables masked out on this sample. Their literals count as
 *                      excluded, so every other variable is tested with them missing too (all of one TM's
 *                      probabilities move together), and they are not tested themselves
 * target:              the sample's target in votes, as the TM's encoded Y; the vote is clipped to [vote_min, vote_max]
 * mse:                 running squared error of the TM in votes, to make the error rise relative
 * lr, cost, p_max:     drop_p[v] += lr * (cost - g_v), clipped to [0, p_max]
 * gain_sum/count:      g_v and 1 added for every variable tested on this sample
 * base_sq_error:       out: the squared error of this sample with only the masked variables missing
 *
 * A clause fires for the base vote when its included literals that are false belong only to masked variables, and
 * it fires only once v is dropped when they belong to v and masked variables, with at least one of v. Leaving v out
 * then moves the vote by delta_v, the sum of those clauses' signed weights, and
 *     g_v = ((target - clip(base + delta_v))^2 - (target - clip(base))^2) / mse
 * is the relative error rise, a one-sample estimate of log MSE without v - log MSE with it. g_v > 0: v's literals
 * block clauses that would vote wrongly, so v is needed and its drop probability goes down; g_v <= cost: it goes up.
 * With positive clauses only, delta_v >= 0 always, so g_v is biased towards "needed": use bipolar clauses.
 * A variable with no literal included in any active clause is not tested (g_v would always be 0), so a variable the
 * forget pressure has just removed is not locked out for good by cost alone. */
void cb_drop_update(
        unsigned int *ta_state,
        int number_of_clauses,
        int number_of_literals,
        int number_of_state_bits,
        unsigned int *literal_active,
        unsigned int *Xi,
        unsigned int *clause_active,
        int *clause_weights,
        int *variable_of_literal,
        int number_of_variables,
        unsigned int *variable_dropped,
        double target,
        int vote_min,
        int vote_max,
        double mse,
        double lr,
        double cost,
        double p_max,
        double *drop_p,
        double *gain_sum,
        double *gain_count,
        double *base_sq_error
)
{
	unsigned int filter;
	if (((number_of_literals) % 32) != 0) {
		filter  = (~(0xffffffff << ((number_of_literals) % 32)));
	} else {
		filter = 0xffffffff;
	}
	unsigned int number_of_ta_chunks = (number_of_literals-1)/32 + 1;

	int *used = (int *)calloc(number_of_variables, sizeof(int));
	double *delta = (double *)calloc(number_of_variables, sizeof(double));
	double base = 0.0;

	for (int j = 0; j < number_of_clauses; ++j) {
		if (!clause_active[j]) {
			continue;
		}
		unsigned int *ta = &ta_state[j*number_of_ta_chunks*number_of_state_bits];
		int v = -1; // -1 fires for the base vote, v >= 0 only once v is dropped, -2 not at all
		for (unsigned int k = 0; k < number_of_ta_chunks; ++k) {
			unsigned int included = ta[k*number_of_state_bits + number_of_state_bits-1] & literal_active[k];
			if (k == number_of_ta_chunks - 1) {
				included &= filter;
			}
			unsigned int inc = included;
			while (inc) {
				int u = variable_of_literal[k*32 + __builtin_ctz(inc)];
				inc &= inc - 1;
				if (u >= 0) {
					used[u] = 1;
				}
			}
			if (v == -2) {
				continue; // still scan for used variables
			}
			unsigned int false_literals = included & ~Xi[k];
			while (false_literals) {
				int u = variable_of_literal[k*32 + __builtin_ctz(false_literals)];
				false_literals &= false_literals - 1;
				if (u >= 0 && variable_dropped != NULL && variable_dropped[u]) {
					continue; // u is masked out on this sample
				}
				if (u < 0 || (v >= 0 && u != v)) {
					v = -2; // false literals on more than one variable
					break;
				}
				v = u;
			}
		}
		if (v == -1) {
			base += clause_weights[j];
		} else if (v >= 0) {
			delta[v] += clause_weights[j];
		}
	}

	double pred = base < vote_min ? vote_min : (base > vote_max ? vote_max : base);
	double e = target - pred;
	*base_sq_error = e*e;
	double norm = mse > 1e-12 ? mse : 1e-12;

	for (int v = 0; v < number_of_variables; ++v) {
		if (!used[v] || (variable_dropped != NULL && variable_dropped[v])) {
			continue;
		}
		double pred_v = base + delta[v];
		pred_v = pred_v < vote_min ? vote_min : (pred_v > vote_max ? vote_max : pred_v);
		double e_v = target - pred_v;
		double g = (e_v*e_v - e*e) / norm;
		gain_sum[v] += g;
		gain_count[v] += 1.0;
		if (lr > 0.0) {
			double p = drop_p[v] + lr * (cost - g);
			drop_p[v] = p < 0.0 ? 0.0 : (p > p_max ? p_max : p);
		}
	}

	free(used);
	free(delta);
}

/* As cb_drop_update, but a variable is tested by shuffling its value instead of leaving its literals out: x_v is
 * replaced by its value in another training row (all its literals from the same row, so the bits stay consistent).
 * A random group S of variables is shuffled first, and every variable v outside S that the clauses use gets
 *     g_v = (loss with S and v shuffled - loss with S shuffled) / mse
 * so only v's own share of the rise counts. Unlike leaving literals out, shuffling can also stop a firing clause.
 *
 * X, row_chunks, e:    the encoded training data, unsigned ints per row, and the row of this sample
 * in_group:            (variables) 0/1, the group S; its variables are not tested on this sample
 * donor:               (variables) the row that each variable's shuffled value comes from
 * base_sq_error:       out: the squared error of this sample with nothing shuffled
 * The other arguments are those of cb_drop_update. */
void cb_shuffle_update(
        unsigned int *ta_state,
        int number_of_clauses,
        int number_of_literals,
        int number_of_state_bits,
        unsigned int *literal_active,
        unsigned int *X,
        int row_chunks,
        int e,
        unsigned int *clause_active,
        int *clause_weights,
        int *variable_of_literal,
        int number_of_variables,
        unsigned int *in_group,
        int *donor,
        double target,
        int vote_min,
        int vote_max,
        double mse,
        double lr,
        double cost,
        double p_max,
        double *drop_p,
        double *gain_sum,
        double *gain_count,
        double *base_sq_error
)
{
	unsigned int number_of_ta_chunks = (number_of_literals-1)/32 + 1;
	unsigned int filter = (number_of_literals % 32) != 0 ? ~(0xffffffff << (number_of_literals % 32)) : 0xffffffff;
	unsigned int *Xi = &X[(size_t)e*row_chunks];

	int *used = (int *)calloc(number_of_variables, sizeof(int));
	double *delta = (double *)calloc(number_of_variables, sizeof(double));
	// per clause: has v a false literal with its own value, and with its shuffled value
	int *own_false = (int *)calloc(number_of_variables, sizeof(int));
	int *shuffled_false = (int *)calloc(number_of_variables, sizeof(int));
	int *in_clause = (int *)calloc(number_of_variables, sizeof(int));
	int *members = (int *)malloc(number_of_variables*sizeof(int));
	double plain = 0.0; // vote with nothing shuffled
	double base = 0.0; // vote with S shuffled

	for (int j = 0; j < number_of_clauses; ++j) {
		if (!clause_active[j]) {
			continue;
		}
		unsigned int *ta = &ta_state[(size_t)j*number_of_ta_chunks*number_of_state_bits];
		int n = 0;
		int fixed_false = 0; // false literals of no variable: never shuffled
		for (unsigned int k = 0; k < number_of_ta_chunks; ++k) {
			unsigned int inc = ta[k*number_of_state_bits + number_of_state_bits-1] & literal_active[k];
			if (k == number_of_ta_chunks - 1) {
				inc &= filter;
			}
			while (inc) {
				int bit = __builtin_ctz(inc);
				inc &= inc - 1;
				int u = variable_of_literal[k*32 + bit];
				int is_false = !((Xi[k] >> bit) & 1);
				if (u < 0) {
					fixed_false |= is_false;
					continue;
				}
				if (!in_clause[u]) {
					in_clause[u] = 1;
					members[n++] = u;
				}
				own_false[u] |= is_false;
				shuffled_false[u] |= !((X[(size_t)donor[u]*row_chunks + k] >> bit) & 1);
			}
		}

		int plain_blocks = fixed_false; // variables that stop the clause
		int blocks = fixed_false; // the same with S shuffled
		for (int m = 0; m < n; ++m) {
			int u = members[m];
			plain_blocks += own_false[u];
			blocks += in_group[u] ? shuffled_false[u] : own_false[u];
		}
		plain += plain_blocks == 0 ? clause_weights[j] : 0;
		base += blocks == 0 ? clause_weights[j] : 0;

		for (int m = 0; m < n; ++m) {
			int u = members[m];
			if (!in_group[u]) {
				int fires = (blocks - own_false[u] + shuffled_false[u]) == 0;
				delta[u] += (fires - (blocks == 0)) * (double)clause_weights[j];
			}
			used[u] = 1;
			in_clause[u] = own_false[u] = shuffled_false[u] = 0;
		}
	}

	double pred = plain < vote_min ? vote_min : (plain > vote_max ? vote_max : plain);
	*base_sq_error = (target - pred)*(target - pred);
	pred = base < vote_min ? vote_min : (base > vote_max ? vote_max : base);
	double loss_group = (target - pred)*(target - pred);
	double norm = mse > 1e-12 ? mse : 1e-12;

	for (int v = 0; v < number_of_variables; ++v) {
		if (!used[v] || in_group[v]) {
			continue;
		}
		double pred_v = base + delta[v];
		pred_v = pred_v < vote_min ? vote_min : (pred_v > vote_max ? vote_max : pred_v);
		double g = ((target - pred_v)*(target - pred_v) - loss_group) / norm;
		gain_sum[v] += g;
		gain_count[v] += 1.0;
		if (lr > 0.0) {
			double p = drop_p[v] + lr * (cost - g);
			drop_p[v] = p < 0.0 ? 0.0 : (p > p_max ? p_max : p);
		}
	}

	free(used);
	free(delta);
	free(own_false);
	free(shuffled_false);
	free(in_clause);
	free(members);
}

/* Type I feedback that demotes clauses with partial or full overlap with the minimal literal set.
 *
 * Algorithm:
 *  1. Pre-pass: randomly select clauses, compute clause output, find Type Ia candidates.
 *  2. Among candidates, find min literal count -> build minimal_literal_set (union of their include bitmasks).
 *  3. Feedback pass:
 *       - Type Ib  if clause shares at least one literal with minimal_literal_set AND has extra literals
 *                  beyond the overlap (partial or full overlap + extras).
 *       - Type Ia  if clause has NO overlap with minimal_literal_set (completely different pattern)
 *                  OR if clause has overlap but no extras (clause is a subset of min_set).
 */
void cb_type_i_feedback_minimal(
        unsigned int *ta_state,
        unsigned int *feedback_to_ta,
        unsigned int *output_one_patches,
        int number_of_clauses,
        int number_of_literals,
        int number_of_state_bits,
        int number_of_patches,
        float update_p,
        float s,
        unsigned int boost_true_positive_feedback,
        unsigned int reuse_random_feedback,
        unsigned int max_included_literals,
        unsigned int *clause_active,
        unsigned int *literal_active,
        unsigned int *Xi
)
{
	unsigned int filter;
	if ((number_of_literals % 32) != 0) {
		filter = (~(0xffffffff << (number_of_literals % 32)));
	} else {
		filter = 0xffffffff;
	}
	unsigned int number_of_ta_chunks = (number_of_literals - 1) / 32 + 1;

	/* Allocate per-clause scratch arrays for the two-pass approach. */
	unsigned int *selected   = (unsigned int *)calloc(number_of_clauses, sizeof(unsigned int));
	unsigned int *clause_out = (unsigned int *)calloc(number_of_clauses, sizeof(unsigned int));
	unsigned int *clause_pat = (unsigned int *)calloc(number_of_clauses, sizeof(unsigned int));
	unsigned int *is_type1a  = (unsigned int *)calloc(number_of_clauses, sizeof(unsigned int));
	int          *lit_count  = (int          *)calloc(number_of_clauses, sizeof(int));
	unsigned int *reference_literal_set = (unsigned int *)calloc(number_of_ta_chunks, sizeof(unsigned int));
	/* count_present[k] = 1 if any Type Ia candidate has exactly k literals (k > 0). */
	unsigned char *count_present = (unsigned char *)calloc(max_included_literals + 2, sizeof(unsigned char));

	/* --- Pre-pass: selection + clause output + Type Ia candidacy --- */
	int has_type1a = 0;

	for (int j = 0; j < number_of_clauses; j++) {
		if ((((float)fast_rand()) / ((float)FAST_RAND_MAX) > update_p) || (!clause_active[j])) {
			selected[j] = 0;
			continue;
		}
		selected[j] = 1;

		unsigned int clause_pos = j * number_of_ta_chunks * number_of_state_bits;
		cb_calculate_clause_output_feedback(
			&ta_state[clause_pos], output_one_patches,
			&clause_out[j], &clause_pat[j],
			number_of_ta_chunks, number_of_state_bits, filter,
			number_of_patches, literal_active, Xi
		);

		if (clause_out[j]) {
			int count = cb_number_of_include_actions(ta_state, j, number_of_literals, number_of_state_bits);
			if (count <= (int)max_included_literals) {
				is_type1a[j] = 1;
				lit_count[j] = count;
				has_type1a   = 1;
				if (count > 0) count_present[count] = 1;
			}
		}
	}

	/* --- Pick a random count from the distinct non-zero counts present, then build reference set --- */
	int num_distinct = 0;
	for (int k = 1; k <= (int)max_included_literals; k++) {
		if (count_present[k]) num_distinct++;
	}

	int selected_count = 0;
	if (has_type1a && num_distinct > 0) {
		/* Uniformly sample one of the distinct counts. */
		int pick = fast_rand() % num_distinct;
		int idx  = 0;
		for (int k = 1; k <= (int)max_included_literals; k++) {
			if (count_present[k]) {
				if (idx == pick) { selected_count = k; break; }
				idx++;
			}
		}
	}

	if (selected_count > 0) {
		for (int j = 0; j < number_of_clauses; j++) {
			if (!is_type1a[j] || lit_count[j] != selected_count) continue;
			unsigned int clause_pos = j * number_of_ta_chunks * number_of_state_bits;
			for (int k = 0; k < number_of_ta_chunks - 1; k++) {
				unsigned int ta_pos = k * number_of_state_bits + number_of_state_bits - 1;
				reference_literal_set[k] |= ta_state[clause_pos + ta_pos];
			}
			unsigned int ta_pos = (number_of_ta_chunks - 1) * number_of_state_bits + number_of_state_bits - 1;
			reference_literal_set[number_of_ta_chunks - 1] |= ta_state[clause_pos + ta_pos] & filter;
		}
	}

	/* plain_type1a only when no non-empty candidates exist at all */
	int use_plain_type1a = (!has_type1a) || (selected_count == 0);

	/* --- Feedback pass --- */
	if (reuse_random_feedback && s > 1.0) {
		cb_initialize_random_streams(feedback_to_ta, number_of_literals, number_of_ta_chunks, s);
	}

	for (int j = 0; j < number_of_clauses; j++) {
		if (!selected[j]) continue;

		unsigned int clause_pos = j * number_of_ta_chunks * number_of_state_bits;

		if (!reuse_random_feedback && s > 1.0) {
			cb_initialize_random_streams(feedback_to_ta, number_of_literals, number_of_ta_chunks, s);
		}

		int give_type1a = 0;

		if (is_type1a[j]) {
			if (use_plain_type1a) {
				give_type1a = 1;
			} else {
				/* Type Ib if clause shares at least one literal with reference_literal_set
				 * AND has extra literals beyond the overlap.
				 * Clauses with zero overlap get Type Ia — different pattern entirely. */
				int has_overlap = 0;
				int has_extra   = 0;
				for (int k = 0; k < number_of_ta_chunks; k++) {
					unsigned int ta_pos = k * number_of_state_bits + number_of_state_bits - 1;
					unsigned int clause_include = ta_state[clause_pos + ta_pos];
					unsigned int min_chunk      = reference_literal_set[k];
					if (k == number_of_ta_chunks - 1) {
						clause_include &= filter;
						min_chunk      &= filter;
					}
					if (clause_include & min_chunk)   has_overlap = 1;
					if (clause_include & ~min_chunk)  has_extra   = 1;
				}
				give_type1a = !(has_overlap && has_extra);
			}
		}

		if (give_type1a) {
			/* Type Ia Feedback */
			unsigned int cp = clause_pat[j];
			for (int k = 0; k < number_of_ta_chunks; k++) {
				unsigned int ta_pos = k * number_of_state_bits;
				if (boost_true_positive_feedback == 1) {
					cb_inc(&ta_state[clause_pos + ta_pos], literal_active[k] & Xi[cp * number_of_ta_chunks + k], number_of_state_bits);
				} else {
					cb_inc(&ta_state[clause_pos + ta_pos], literal_active[k] & Xi[cp * number_of_ta_chunks + k] & (~feedback_to_ta[k]), number_of_state_bits);
				}
				if (s > 1.0) {
					cb_dec(&ta_state[clause_pos + ta_pos], literal_active[k] & (~Xi[cp * number_of_ta_chunks + k]) & feedback_to_ta[k], number_of_state_bits);
				} else {
					cb_dec(&ta_state[clause_pos + ta_pos], literal_active[k] & (~Xi[cp * number_of_ta_chunks + k]), number_of_state_bits);
				}
			}
		} else {
			/* Type Ib Feedback */
			for (int k = 0; k < number_of_ta_chunks; k++) {
				unsigned int ta_pos = k * number_of_state_bits;
				if (s > 1.0) {
					cb_dec(&ta_state[clause_pos + ta_pos], literal_active[k] & feedback_to_ta[k], number_of_state_bits);
				} else {
					cb_dec(&ta_state[clause_pos + ta_pos], literal_active[k], number_of_state_bits);
				}
			}
		}
	}

	free(selected);
	free(clause_out);
	free(clause_pat);
	free(is_type1a);
	free(lit_count);
	free(reference_literal_set);
	free(count_present);
}

void cb_type_ii_feedback(
        unsigned int *ta_state,
        unsigned int *output_one_patches,
        int number_of_clauses,
        int number_of_literals,
        int number_of_state_bits,
        int number_of_patches,
        float update_p,
        unsigned int *clause_active,
        unsigned int *literal_active,
        unsigned int *Xi
)
{
	unsigned int filter;
	if (((number_of_literals) % 32) != 0) {
		filter  = (~(0xffffffff << ((number_of_literals) % 32)));
	} else {
		filter = 0xffffffff;
	}
	unsigned int number_of_ta_chunks = (number_of_literals-1)/32 + 1;

	for (int j = 0; j < number_of_clauses; j++) {
		if ((((float)fast_rand())/((float)FAST_RAND_MAX) > update_p) || (!clause_active[j])) {
			continue;
		}

		unsigned int clause_pos = j*number_of_ta_chunks*number_of_state_bits;

		unsigned int clause_output;
		unsigned int clause_patch;
		cb_calculate_clause_output_feedback(&ta_state[clause_pos], output_one_patches, &clause_output, &clause_patch, number_of_ta_chunks, number_of_state_bits, filter, number_of_patches, literal_active, Xi);

		if (clause_output) {				
			for (int k = 0; k < number_of_ta_chunks; ++k) {
				unsigned int ta_pos = k*number_of_state_bits;
				cb_inc(&ta_state[clause_pos + ta_pos], literal_active[k] & (~Xi[clause_patch*number_of_ta_chunks + k]), number_of_state_bits);
			}
		}
	}
}

void cb_type_iii_feedback(
        unsigned int *ta_state,
        unsigned int *ind_state,
        unsigned int *clause_and_target,
        unsigned int *output_one_patches,
        int number_of_clauses,
        int number_of_literals,
        int number_of_state_bits_ta,
        int number_of_state_bits_ind,
        int number_of_patches,
        float update_p,
        float d,
        unsigned int *clause_active,
        unsigned int *literal_active,
        unsigned int *Xi,
        unsigned int target
)
{
	unsigned int filter;
	if (((number_of_literals) % 32) != 0) {
		filter  = (~(0xffffffff << ((number_of_literals) % 32)));
	} else {
		filter = 0xffffffff;
	}
	unsigned int number_of_ta_chunks = (number_of_literals-1)/32 + 1;

	for (int j = 0; j < number_of_clauses; ++j) {
		if ((!clause_active[j])) {
			continue;
		}

		unsigned int clause_pos_ta = j*number_of_ta_chunks*number_of_state_bits_ta;
		unsigned int clause_pos_ind = j*number_of_ta_chunks*number_of_state_bits_ind;

		unsigned int clause_output;
		unsigned int clause_patch;
		cb_calculate_clause_output_feedback(
		    &ta_state[clause_pos_ta],
		    output_one_patches,
		    &clause_output,
		    &clause_patch,
		    number_of_ta_chunks,
		    number_of_state_bits_ta,
		    filter,
		    number_of_patches,
		    literal_active,
		    Xi
        );

		if (clause_output) {
			if (target) {
				if (((float)fast_rand())/((float)FAST_RAND_MAX) <= (1.0 - 1.0/d)) {
					for (int k = 0; k < number_of_ta_chunks; ++k) {

						unsigned int ind_pos = k*number_of_state_bits_ind;
						cb_inc(
						    &ind_state[clause_pos_ind + ind_pos],
						    literal_active[k] & clause_and_target[j * number_of_ta_chunks + k] & Xi[clause_patch * number_of_ta_chunks + k],
						    number_of_state_bits_ind
                        );
					}
				}
			}

			for (int k = 0; k < number_of_ta_chunks; ++k) {
				unsigned int ind_pos = k*number_of_state_bits_ind;
				// Decrease if clause is true and literal is true
				cb_dec(
                    &ind_state[clause_pos_ind + ind_pos],
                    literal_active[k] & (~clause_and_target[j * number_of_ta_chunks + k]) & Xi[clause_patch*number_of_ta_chunks + k],
                    number_of_state_bits_ind);
			}

			// Invert literals
			for (int k = 0; k < number_of_ta_chunks; ++k) {
				unsigned int remove;
				if (target) {
				 	remove = clause_and_target[j*number_of_ta_chunks + k];
				} else {
					remove = 0;
				}
				unsigned int add = ~clause_and_target[j*number_of_ta_chunks + k];
				clause_and_target[j*number_of_ta_chunks + k] |= add;
				clause_and_target[j*number_of_ta_chunks + k] &= (~remove);
			}
		}

		// Included
		if (!clause_output) {
			int offending_literal = cb_calculate_clause_output_single_false_literal(&ta_state[clause_pos_ta], output_one_patches, number_of_ta_chunks, number_of_state_bits_ta, filter, number_of_patches, literal_active, Xi);
			if (offending_literal != - 1) {
				unsigned int ta_chunk = offending_literal / 32;
				unsigned int ta_pos = offending_literal % 32;

				if ((clause_and_target[j*number_of_ta_chunks + ta_chunk] & (1 << ta_pos)) == 0) {
					clause_and_target[j*number_of_ta_chunks + ta_chunk] |= (1 << ta_pos);
				} else if (target) {
					clause_and_target[j*number_of_ta_chunks + ta_chunk] &= (~(1 << ta_pos));
				}
			}
		}

		if ((((float)fast_rand())/((float)FAST_RAND_MAX) > update_p) || (!clause_active[j])) {
			continue;
		}

		for (int k = 0; k < number_of_ta_chunks; ++k) {
			unsigned int ta_pos = k*number_of_state_bits_ta;
			unsigned int ind_pos = k*number_of_state_bits_ind;

			cb_dec(
			    &ta_state[clause_pos_ta + ta_pos],
			    literal_active[k] & (~ind_state[clause_pos_ind + ind_pos + number_of_state_bits_ind - 1]),
			    number_of_state_bits_ta
            );
		}


	}
}

void cb_calculate_clause_outputs_predict(
        unsigned int *ta_state,
        int number_of_clauses,
        int number_of_literals,
        int number_of_state_bits,
        int number_of_patches,
        unsigned int *clause_output,
        unsigned int *Xi
)
{
	unsigned int filter;
	if (((number_of_literals) % 32) != 0) {
		filter  = (~(0xffffffff << ((number_of_literals) % 32)));
	} else {
		filter = 0xffffffff;
	}
	unsigned int number_of_ta_chunks = (number_of_literals-1)/32 + 1;

	for (int j = 0; j < number_of_clauses; j++) {
		unsigned int clause_pos = j*number_of_ta_chunks*number_of_state_bits;
		clause_output[j] = cb_calculate_clause_output_predict(&ta_state[clause_pos], number_of_ta_chunks, number_of_state_bits, filter, number_of_patches, Xi);
	}
}

void cb_initialize_incremental_clause_calculation(
        unsigned int *ta_state,
        unsigned int *literal_clause_map,
        unsigned int *literal_clause_map_pos,
        unsigned int *false_literals_per_clause,
        int number_of_clauses,
        int number_of_literals,
        int number_of_state_bits,
        unsigned int *previous_Xi
)
{
	unsigned int filter;
	if (((number_of_literals) % 32) != 0) {
		filter  = (~(0xffffffff << ((number_of_literals) % 32)));
	} else {
		filter = 0xffffffff;
	}
	unsigned int number_of_ta_chunks = (number_of_literals-1)/32 + 1;

	// Initialize all literals as false for the previous example per patch
	for (int k = 0; k < number_of_ta_chunks; ++k) {
		previous_Xi[k] = 0;
	}

	// Initialize all false literal counters to 0 per patch
	for (int j = 0; j < number_of_clauses; ++j) {
		false_literals_per_clause[j] = 0;
	}

	// Build the literal clause map, and update the false literal counters
	// Start filling out the map from position 0
	unsigned int pos = 0;
	for (int k = 0; k < number_of_literals; ++k) {
		unsigned int ta_chunk = k / 32;
		unsigned int chunk_pos = k % 32;

		// For each literal, find out which clauses includes it
		for (int j = 0; j < number_of_clauses; ++j) {	
			// Obtain the clause ta chunk containing the literal decision (exclude/include)
			unsigned int clause_ta_chunk = j * number_of_ta_chunks * number_of_state_bits + ta_chunk * number_of_state_bits + number_of_state_bits - 1;
			if (ta_state[clause_ta_chunk] & (1 << chunk_pos)) {
				// Literal k included in clause j
				literal_clause_map[pos] = j;

				++false_literals_per_clause[j];
				++pos;
			}
		}
		literal_clause_map_pos[k] = pos;
	}

	// Make empty clauses false
	for (int j = 0; j < number_of_clauses; ++j) {
		if (false_literals_per_clause[j] == 0) {
			false_literals_per_clause[j] = 1;
		}
	}
}



// This function retrieves the count of literals from the given Tsetlin Automaton state.
// ta_state: an array representing the state of the Tsetlin Automaton.
// number_of_clauses: the total number of clauses in the TA.
// number_of_literals: the total number of literals in the TA.
// number_of_state_bits: the number of bits used to represent each state in the TA.
// result: an array to store the count of each literal.
void cb_get_literals(
    const unsigned int *ta_state,
    unsigned int number_of_clauses,
    unsigned int number_of_literals,
    unsigned int number_of_state_bits,
    unsigned int *result
){
    // Calculate the number of chunks required to represent all literals.
    unsigned int number_of_ta_chunks = (number_of_literals-1)/32 + 1;

    // Iterate through all the clauses.
    for (unsigned int j = 0; j < number_of_clauses; j++) {
        // Iterate through all the literals.
        for (unsigned int k = 0; k < number_of_literals; k++) {

            // Determine which chunk the literal is in and its position within the chunk.
            unsigned int ta_chunk = k / 32;
            unsigned int chunk_pos = k % 32;

            // Calculate the position of the literal in the TA state array.
            unsigned int pos = j * number_of_ta_chunks * number_of_state_bits + ta_chunk * number_of_state_bits + number_of_state_bits-1;

            // Check if the literal is present (bit is set) in the TA state array.
            if ((ta_state[pos] & (1 << chunk_pos)) > 0) {
                // Increment the count of the literal in the result array.
                unsigned int result_pos = j * number_of_literals + k;
                result[result_pos] = 1;
            }
        }
    }
}

void cb_calculate_clause_outputs_incremental_batch(
        unsigned int * literal_clause_map,
        unsigned int *literal_clause_map_pos,
        unsigned int *false_literals_per_clause,
        int number_of_clauses,
        int number_of_literals,
        int number_of_patches,
        unsigned int *clause_output,
        unsigned int *previous_Xi,
        unsigned int *Xi,
        int batch_size
)
{
	unsigned int filter;
	if (((number_of_literals) % 32) != 0) {
		filter  = (~(0xffffffff << ((number_of_literals) % 32)));
	} else {
		filter = 0xffffffff;
	}
	unsigned int number_of_ta_chunks = (number_of_literals-1)/32 + 1;

	unsigned int *current_Xi = Xi;
	for (int b = 0; b < batch_size; ++b) {
		for (int j = 0; j < number_of_clauses; ++j) {
			clause_output[b*number_of_clauses + j] = 0;
		}

		for (int patch = 0; patch < number_of_patches; ++patch) {
			cb_calculate_clause_outputs_incremental(literal_clause_map, literal_clause_map_pos, false_literals_per_clause, number_of_clauses, number_of_literals, previous_Xi, current_Xi);
			for (int j = 0; j < number_of_clauses; ++j) {
				if (false_literals_per_clause[j] == 0) {
					clause_output[b*number_of_clauses + j] = 1;
				}
			}
			current_Xi += number_of_ta_chunks;
		}
	}
}

void cb_calculate_clause_outputs_incremental(
        unsigned int * literal_clause_map,
        unsigned int *literal_clause_map_pos,
        unsigned int *false_literals_per_clause,
        int number_of_clauses,
        int number_of_literals,
        unsigned int *previous_Xi,
        unsigned int *Xi
)
{
	unsigned int filter;
	if (((number_of_literals) % 32) != 0) {
		filter  = (~(0xffffffff << ((number_of_literals) % 32)));
	} else {
		filter = 0xffffffff;
	}
	unsigned int number_of_ta_chunks = (number_of_literals-1)/32 + 1;

	// Look up each in literal clause map
	unsigned int start_pos = 0;
	for (int k = 0; k < number_of_literals; ++k) {
		unsigned int ta_chunk = k / 32;
		unsigned int chunk_pos = k % 32;

		// Check which literals have changed
		if ((Xi[ta_chunk] & (1 << chunk_pos)) && !(previous_Xi[ta_chunk] & (1 << chunk_pos))) {
			// If the literal now is True, decrement the false literal counter of all clauses including the literal
			for (int j = 0; j < literal_clause_map_pos[k] - start_pos; ++j) {
				--false_literals_per_clause[literal_clause_map[start_pos + j]];
			}
		} else if (!(Xi[ta_chunk] & (1 << chunk_pos)) && (previous_Xi[ta_chunk] & (1 << chunk_pos))) {
			// If the literal now is False, increment the false counter of all clauses including literal
			for (int j = 0; j < literal_clause_map_pos[k] - start_pos; ++j) {
				++false_literals_per_clause[literal_clause_map[start_pos + j]];
			}
		}

		start_pos = literal_clause_map_pos[k];
	}

	// Copy current Xi to previous_Xi
	for (int k = 0; k < number_of_ta_chunks; ++k) {
		previous_Xi[k] = Xi[k];
	}
}

void cb_calculate_clause_outputs_update(
        unsigned int *ta_state,
        int number_of_clauses,
        int number_of_literals,
        int number_of_state_bits,
        int number_of_patches,
        unsigned int *clause_output,
        unsigned int *literal_active,
        unsigned int *Xi
)
{
	unsigned int filter;
	if (((number_of_literals) % 32) != 0) {
		filter  = (~(0xffffffff << ((number_of_literals) % 32)));
	} else {
		filter = 0xffffffff;
	}

	unsigned int number_of_ta_chunks = (number_of_literals-1)/32 + 1;

	for (int j = 0; j < number_of_clauses; j++) {
		unsigned int clause_pos = j*number_of_ta_chunks*number_of_state_bits;
		clause_output[j] = cb_calculate_clause_output_update(&ta_state[clause_pos], number_of_ta_chunks, number_of_state_bits, filter, number_of_patches, literal_active, Xi);
	}
}

void cb_calculate_clause_outputs_patchwise(
        unsigned int *ta_state,
        int number_of_clauses,
        int number_of_literals,
        int number_of_state_bits,
        int number_of_patches,
        unsigned int *clause_output,
        unsigned int *Xi
)
{
	unsigned int filter;
	if (((number_of_literals) % 32) != 0) {
		filter  = (~(0xffffffff << ((number_of_literals) % 32)));
	} else {
		filter = 0xffffffff;
	}

	unsigned int number_of_ta_chunks = (number_of_literals-1)/32 + 1;

	for (int j = 0; j < number_of_clauses; j++) {
		unsigned int clause_pos = j*number_of_ta_chunks*number_of_state_bits;
		cb_calculate_clause_output_patchwise(&ta_state[clause_pos], number_of_ta_chunks, number_of_state_bits, filter, number_of_patches, &clause_output[j*number_of_patches], Xi);
	}
}

void cb_calculate_literal_frequency(
        unsigned int *ta_state,
        int number_of_clauses,
        int number_of_literals,
        int number_of_state_bits,
        unsigned int *clause_active,
        unsigned int *literal_count
)
{
	unsigned int number_of_ta_chunks = (number_of_literals-1)/32 + 1;

	for (int k = 0; k < number_of_literals; k++) {
		literal_count[k] = 0;
	}
	
	for (int j = 0; j < number_of_clauses; j++) {
		if ((!clause_active[j])) {
			continue;
		}

		for (int k = 0; k < number_of_literals; k++) {
			unsigned int ta_chunk = k / 32;
			unsigned int chunk_pos = k % 32;
			unsigned int pos = j * number_of_ta_chunks * number_of_state_bits + ta_chunk * number_of_state_bits + number_of_state_bits-1;
			if ((ta_state[pos] & (1 << chunk_pos)) > 0) {
				literal_count[k] += 1;
			}
		}
	}
}

void cb_included_literals(
        unsigned int *ta_state,
        int number_of_clauses,
        int number_of_literals,
        int number_of_state_bits,
        unsigned int *actions
)
{
	unsigned int number_of_ta_chunks = (number_of_literals-1)/32 + 1;

	for (int k = 0; k < number_of_ta_chunks; k++) {
		actions[k] = 0;
	}
	
	for (int j = 0; j < number_of_clauses; j++) {	
		for (int k = 0; k < number_of_ta_chunks; k++) {
			unsigned int pos = j * number_of_ta_chunks * number_of_state_bits + k * number_of_state_bits + number_of_state_bits-1;
			actions[k] |= ta_state[pos];
		}
	}
}

int cb_number_of_include_actions(
        unsigned int *ta_state,
        int clause,
        int number_of_literals,
        int number_of_state_bits
)
{
	unsigned int filter;
	if (((number_of_literals) % 32) != 0) {
		filter  = (~(0xffffffff << ((number_of_literals) % 32)));
	} else {
		filter = 0xffffffff;
	}
	unsigned int number_of_ta_chunks = (number_of_literals-1)/32 + 1;
	
	unsigned int clause_pos = clause*number_of_ta_chunks*number_of_state_bits;

	int number_of_include_actions = 0;
	for (int k = 0; k < number_of_ta_chunks-1; ++k) {
		unsigned int ta_pos = k*number_of_state_bits + number_of_state_bits-1;
		number_of_include_actions += __builtin_popcount(ta_state[clause_pos + ta_pos]);
	}
	unsigned int ta_pos = (number_of_ta_chunks-1)*number_of_state_bits + number_of_state_bits-1;
	number_of_include_actions += __builtin_popcount(ta_state[clause_pos + ta_pos] & filter);

	return(number_of_include_actions);
}
