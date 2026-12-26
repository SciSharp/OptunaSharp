using System;
using System.Linq;
using Microsoft.Extensions.DependencyInjection;
using OptunaSharp.Internal;
using OptunaSharp.Storages;
using OptunaSharp.Storages.Journal;

namespace OptunaSharp.Extensions;

/// <summary>
///     What an <c>Add…</c> method of any OptunaSharp package registers when the container is to build the object: one object under its own type and
///     under the abstractions it serves, and for every call an object of its own.
/// </summary>
/// <remarks>
///     <para>
///         An abstraction used to be forwarded by asking the container for the object's own type, which gives the one that was registered last. Two
///         stores registered one after the other were both the second one then, without an error: files meant for the first bucket were
///         in the second (production review 2026-12-25, CLOUD-8).
///     </para>
///     <para>
///         Keyed services would do this in a line. But an application may bring a container that does not know them, and a library that goes through
///         the collection without being prepared for them fails at the first keyed entry. So each call leaves a slot of its own, and its types
///         look for that slot among all of them. Looking builds nothing: a slot builds its object when it is asked for it.
///     </para>
/// </remarks>
internal static class SharedRegistration
{
    /// <summary>Registers an object under its own type and the types it serves.</summary>
    /// <typeparam name="T">The object's own type.</typeparam>
    /// <param name="services">The service collection to add to.</param>
    /// <param name="factory">Builds the object.</param>
    /// <param name="lifetime">How long an object is used: one for the application, one for each scope, or a new one every time.</param>
    /// <param name="served">The abstractions under which it is to be found as well.</param>
    /// <returns>Gives the object that this call has registered, for a registration that builds on it.</returns>
    internal static Func<IServiceProvider, T> AddShared<T>(
        this IServiceCollection services, Func<IServiceProvider, T> factory, ServiceLifetime lifetime, params Type[] served) where T : class
    {
        Func<IServiceProvider, object> find = services.AddShared(typeof(T), factory, lifetime, served);
        return provider => (T)find(provider);
    }

    /// <summary>The same for a type that is only known at run time.</summary>
    /// <param name="services">The service collection to add to.</param>
    /// <param name="type">The object's own type.</param>
    /// <param name="factory">Builds the object.</param>
    /// <param name="lifetime">How long an object is used.</param>
    /// <param name="served">The abstractions under which it is to be found as well.</param>
    /// <returns>Gives the object that this call has registered.</returns>
    internal static Func<IServiceProvider, object> AddShared(
        this IServiceCollection services, Type type, Func<IServiceProvider, object> factory, ServiceLifetime lifetime, params Type[] served)
    {
        // Slots of different lifetimes have different types. Asking for all slots from the application's root would fail otherwise as soon as one of them
        // belongs to a scope.
        Func<IServiceProvider, object> find = lifetime switch
        {
            ServiceLifetime.Singleton => AddSlot<OfTheApplication>(services, factory, lifetime),
            ServiceLifetime.Scoped => AddSlot<OfAScope>(services, factory, lifetime),
            _ => factory, // a new object every time, so there is nothing to share
        };
        foreach (Type name in served.Prepend(type))
            services.Add(new ServiceDescriptor(name, find, lifetime));
        return find;
    }

    /// <summary>
    ///     Registers a journal backend, a <see cref="JournalStorage" /> over it, and that storage as <see cref="BaseStorage" />. The backend's connection
    ///     is closed at the end of the lifetime, also when nobody has asked for the backend itself.
    /// </summary>
    /// <typeparam name="T">The backend's type.</typeparam>
    /// <param name="services">The service collection to add to.</param>
    /// <param name="factory">Builds the backend.</param>
    /// <param name="lifetime">The lifetime of all of them.</param>
    /// <returns>The same <paramref name="services" />, for chaining.</returns>
    internal static IServiceCollection AddSharedJournal<T>(
        this IServiceCollection services, Func<IServiceProvider, T> factory, ServiceLifetime lifetime) where T : BaseJournalBackend
    {
        Func<IServiceProvider, T> backend = services.AddShared(factory, lifetime);
        services.AddShared<JournalStorage>(provider => new OwningJournalStorage(backend(provider)), lifetime, typeof(BaseStorage));
        return services;
    }

    /// <summary>The same for a backend that the application has built and closes itself.</summary>
    /// <typeparam name="T">The backend's type.</typeparam>
    /// <param name="services">The service collection to add to.</param>
    /// <param name="backend">The backend.</param>
    /// <returns>The same <paramref name="services" />, for chaining.</returns>
    internal static IServiceCollection AddSharedJournal<T>(this IServiceCollection services, T backend) where T : BaseJournalBackend
    {
        // As an instance, because a container disposes what a factory has given it, but never an instance that it was handed.
        services.AddSingleton(backend);
        services.AddShared<JournalStorage>(_ => new JournalStorage(backend), ServiceLifetime.Singleton, typeof(BaseStorage));
        return services;
    }

    /// <summary>Leaves a slot in the container.</summary>
    /// <typeparam name="TLifetime">A mark for the lifetime.</typeparam>
    /// <param name="services">The service collection to add to.</param>
    /// <param name="factory">Builds the slot's object.</param>
    /// <param name="lifetime">The lifetime.</param>
    /// <returns>Gives this slot's object.</returns>
    private static Func<IServiceProvider, object> AddSlot<TLifetime>(
        IServiceCollection services, Func<IServiceProvider, object> factory, ServiceLifetime lifetime)
    {
        var call = new object();
        services.Add(new ServiceDescriptor(typeof(Slot<TLifetime>), provider => new Slot<TLifetime>(call, () => factory(provider)), lifetime));
        // The container disposes the object, because it gets it from the registrations that call this.
        return provider => provider.GetServices<Slot<TLifetime>>().First(slot => slot.Call == call).Object;
    }

    /// <summary>The place for the object of one call, in the application or in one scope.</summary>
    /// <typeparam name="TLifetime">A mark for the lifetime.</typeparam>
    /// <param name="call">What identifies the call.</param>
    /// <param name="build">Builds the object.</param>
    private sealed class Slot<TLifetime>(object call, Func<object> build)
    {
        private readonly object _gate = new();
        private object? _object;

        /// <summary>What identifies the call.</summary>
        public object Call => call;

        /// <summary>The object, built at first use. A failure is not remembered: the next one to ask tries again, as with any registration of the container.</summary>
        public object Object
        {
            get
            {
                using (MonitorGate.Scope(_gate)) // building a sampler that lives in Python needs the GIL, which a thread that waits here may hold
                    return _object ??= build();
            }
        }
    }

    /// <summary>Marks the slots of singletons.</summary>
    private sealed class OfTheApplication;

    /// <summary>Marks the slots of scoped services.</summary>
    private sealed class OfAScope;
}
