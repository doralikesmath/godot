/**************************************************************************/
/*  test_gltf_lights.h                                                    */
/**************************************************************************/
/*                         This file is part of:                          */
/*                             GODOT ENGINE                               */
/*                        https://godotengine.org                         */
/**************************************************************************/
/* Copyright (c) 2014-present Godot Engine contributors (see AUTHORS.md). */
/* Copyright (c) 2007-2014 Juan Linietsky, Ariel Manzur.                  */
/*                                                                        */
/* Permission is hereby granted, free of charge, to any person obtaining  */
/* a copy of this software and associated documentation files (the        */
/* "Software"), to deal in the Software without restriction, including    */
/* without limitation the rights to use, copy, modify, merge, publish,    */
/* distribute, sublicense, and/or sell copies of the Software, and to     */
/* permit persons to whom the Software is furnished to do so, subject to  */
/* the following conditions:                                              */
/*                                                                        */
/* The above copyright notice and this permission notice shall be         */
/* included in all copies or substantial portions of the Software.        */
/*                                                                        */
/* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,        */
/* EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF     */
/* MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. */
/* IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY   */
/* CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,   */
/* TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE      */
/* SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.                 */
/**************************************************************************/


#pragma once

#include "tests/test_macros.h"

#include "modules/gltf/extensions/gltf_light.h"
#include "scene/3d/light_3d.h"

// [SceneTree]: Light3D nodes need the rendering server, which the runner only starts for SceneTree cases.

namespace TestGltfLights {

// KHR_lights_punctual spot cone (t^2 with t linear in cos between outer and inner) and Godot's 1 - x^(1/att) carry
// the same light when att = 2 (1 - x_i) / (1 + 2 x_i), x_i = (1 - cos inner) / (1 - cos outer).
static float expected_att(float p_inner, float p_outer) {
	const float x = (1.0f - Math::cos(p_inner)) / (1.0f - Math::cos(p_outer));
	return 2.0f * (1.0f - x) / (1.0f + 2.0f * x);
}

static Ref<GLTFLight> make_spot(float p_inner, float p_outer) {
	Ref<GLTFLight> l;
	l.instantiate();
	l->set_light_type("spot");
	l->set_outer_cone_angle(p_outer);
	l->set_inner_cone_angle(p_inner);
	return l;
}

TEST_CASE("[SceneTree][GLTF] Spot cone edge: import keeps the glTF cone's light") {
	const float outer = Math::deg_to_rad(55.0f);
	// Blender exports inner = outer * (1 - blend): blend 0.8 at 110 degrees.
	Ref<GLTFLight> l = make_spot(outer * 0.2f, outer);
	SpotLight3D *s = Object::cast_to<SpotLight3D>(l->to_node());
	REQUIRE(s != nullptr);
	CHECK(s->get_param(Light3D::PARAM_SPOT_ATTENUATION) == doctest::Approx(expected_att(outer * 0.2f, outer)).epsilon(1e-4));
	CHECK(s->get_param(Light3D::PARAM_SPOT_ATTENUATION) == doctest::Approx(1.762f).epsilon(1e-3));
	memdelete(s);

	// Inner 0: the softest glTF cone (attenuation 2); inner == outer: a hard edge (0).
	s = Object::cast_to<SpotLight3D>(make_spot(0.0f, outer)->to_node());
	CHECK(s->get_param(Light3D::PARAM_SPOT_ATTENUATION) == doctest::Approx(2.0f));
	memdelete(s);
	s = Object::cast_to<SpotLight3D>(make_spot(outer, outer)->to_node());
	CHECK(s->get_param(Light3D::PARAM_SPOT_ATTENUATION) == doctest::Approx(0.0f));
	memdelete(s);
}

TEST_CASE("[SceneTree][GLTF] Spot cone edge: export inverts import") {
	const float outer = Math::deg_to_rad(35.0f);
	for (float ratio : { 0.1f, 0.4f, 0.8f }) {
		SpotLight3D *s = Object::cast_to<SpotLight3D>(make_spot(outer * ratio, outer)->to_node());
		REQUIRE(s != nullptr);
		Ref<GLTFLight> back = GLTFLight::from_node(s);
		CHECK(back->get_outer_cone_angle() == doctest::Approx(outer).epsilon(1e-4));
		CHECK(back->get_inner_cone_angle() == doctest::Approx(outer * ratio).epsilon(1e-3));
		memdelete(s);
	}
	// Softer than any glTF cone (attenuation > 2): inner 0.
	SpotLight3D *s = memnew(SpotLight3D);
	s->set_param(Light3D::PARAM_SPOT_ANGLE, 35.0f);
	s->set_param(Light3D::PARAM_SPOT_ATTENUATION, 5.0f);
	CHECK(GLTFLight::from_node(s)->get_inner_cone_angle() == doctest::Approx(0.0f).epsilon(1e-4));
	memdelete(s);
}

} // namespace TestGltfLights
