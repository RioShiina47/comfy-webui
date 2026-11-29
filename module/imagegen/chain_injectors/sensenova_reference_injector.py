def inject(assembler, chain_definition, chain_items):
    if not chain_items:
        return

    # Reference images must sit upstream of SenseNovaConditioning: its encode
    # step is what converts them into reference latents for the sampler.
    target_name = chain_definition.get('conditioning_node', 'sensenova_conditioning')

    if target_name not in assembler.node_map:
        print(f"Warning: Node '{target_name}' not found for SenseNova Reference chain. Skipping.")
        return

    target_id = assembler.node_map[target_name]

    if 'conditioning' not in assembler.workflow[target_id]['inputs'] or 'negative' not in assembler.workflow[target_id]['inputs']:
        print(f"Warning: Node '{target_name}' missing conditioning/negative inputs. Skipping.")
        return

    current_pos_conditioning = assembler.workflow[target_id]['inputs']['conditioning']
    current_neg_conditioning = assembler.workflow[target_id]['inputs']['negative']

    ref_images_id = assembler._get_unique_id()
    if hasattr(assembler, '_get_node_template'):
        ref_images_node = assembler._get_node_template("HiDreamO1ReferenceImages")
    else:
        ref_images_node = assembler._get_node_template_from_api("HiDreamO1ReferenceImages")
    
    if 'images' in ref_images_node['inputs']:
        del ref_images_node['inputs']['images']
        
    ref_images_node['inputs']['positive'] = current_pos_conditioning
    ref_images_node['inputs']['negative'] = current_neg_conditioning

    for i, img_filename in enumerate(chain_items):
        if i >= 10:
            break
            
        load_id = assembler._get_unique_id()
        if hasattr(assembler, '_get_node_template'):
            load_node = assembler._get_node_template("LoadImage")
        else:
            load_node = assembler._get_node_template_from_api("LoadImage")
        load_node['inputs']['image'] = img_filename
        load_node['_meta']['title'] = f"Load Reference Image {i+1}"
        assembler.workflow[load_id] = load_node
        
        scale_id = assembler._get_unique_id()
        if hasattr(assembler, '_get_node_template'):
            scale_node = assembler._get_node_template("ImageScaleToTotalPixels")
        else:
            scale_node = assembler._get_node_template_from_api("ImageScaleToTotalPixels")
        scale_node['inputs']['megapixels'] = 1.0
        scale_node['inputs']['upscale_method'] = "lanczos"
        scale_node['inputs']['image'] = [load_id, 0]
        scale_node['_meta']['title'] = f"Scale Reference {i+1}"
        assembler.workflow[scale_id] = scale_node
        
        ref_images_node['inputs'][f'images.image_{i+1}'] = [scale_id, 0]

    assembler.workflow[ref_images_id] = ref_images_node

    assembler.workflow[target_id]['inputs']['conditioning'] = [ref_images_id, 0]
    assembler.workflow[target_id]['inputs']['negative'] = [ref_images_id, 1]

    print(f"SenseNova Reference injector applied. Re-routed '{target_name}' through {min(len(chain_items), 10)} reference images.")
