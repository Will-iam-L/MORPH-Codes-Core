def log_values(cost, obj1, obj2, obj3, grad_norms, epoch, batch_id, step,
               log_likelihood, reinforce_loss, bl_loss, tb_logger, opts):
    avg_cost = cost.mean().item()
    avg_obj1 = obj1.mean().item() if obj1 is not None else None
    avg_obj2 = obj2.mean().item() if obj2 is not None else None
    avg_obj3 = obj3.mean().item() if obj3 is not None else None
    grad_norms, grad_norms_clipped = grad_norms

    # Log values to screen
    print(
        'epoch: {}, train_batch_id: {}, avg_cost: {}, avg_obj1: {}, avg_obj2: {}, avg_obj3: {}'.format(epoch, batch_id,
                                                                                                       avg_cost,
                                                                                                       avg_obj1,
                                                                                                       avg_obj2,
                                                                                                       avg_obj3))

    print('grad_norm: {}, clipped: {}'.format(grad_norms[0], grad_norms_clipped[0]))

    # Log values to tensorboard
    if not opts.no_tensorboard:
        tb_logger.log_value('avg_cost', avg_cost, step)

        tb_logger.log_value('actor_loss', reinforce_loss.item(), step)
        tb_logger.log_value('nll', -log_likelihood.mean().item(), step)

        tb_logger.log_value('grad_norm', grad_norms[0], step)
        tb_logger.log_value('grad_norm_clipped', grad_norms_clipped[0], step)

        tb_logger.log_value('avg_obj1', avg_obj1, step) if avg_obj1 is not None else None
        tb_logger.log_value('avg_obj2', avg_obj2, step) if avg_obj2 is not None else None
        tb_logger.log_value('avg_obj3', avg_obj3, step) if avg_obj3 is not None else None

        if opts.baseline == 'critic':
            tb_logger.log_value('critic_loss', bl_loss.item(), step)
            tb_logger.log_value('critic_grad_norm', grad_norms[1], step)
            tb_logger.log_value('critic_grad_norm_clipped', grad_norms_clipped[1], step)
